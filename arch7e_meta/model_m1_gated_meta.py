"""
EXPERIMENT M1: M0 + classification-only gated META fusion + attention
pooling. Segmentation path is COMPLETELY UNCHANGED from M0 -- META
influences ONLY the classification branch via a learned gate, so it
can be ignored per-sample if not useful.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, reduced, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        s = self.pool(x)
        s = self.relu(self.fc1(s))
        s = self.sigmoid(self.fc2(s))
        return x * s


class AttentionGate(nn.Module):
    def __init__(self, gate_channels, skip_channels, inter_channels):
        super().__init__()
        self.theta_x = nn.Conv2d(skip_channels, inter_channels, kernel_size=1)
        self.phi_g = nn.Conv2d(gate_channels, inter_channels, kernel_size=1)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, g, x):
        theta_x = self.theta_x(x)
        phi_g = self.phi_g(g)
        if theta_x.shape[-2:] != phi_g.shape[-2:]:
            phi_g = F.interpolate(phi_g, size=theta_x.shape[-2:], mode="bilinear", align_corners=False)
        f = self.relu(theta_x + phi_g)
        psi = self.sigmoid(self.psi(f))
        return x * psi


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.attn = AttentionGate(gate_channels=out_ch, skip_channels=skip_ch, inter_channels=max(out_ch // 2, 8))
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        attn_skip = self.attn(g=x, x=skip)
        x = torch.cat([x, attn_skip], dim=1)
        return self.conv(x)


class SwinEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.Swin_T_Weights.DEFAULT if pretrained else None
        swin = models.swin_t(weights=weights)
        self.features = swin.features

    def forward(self, x):
        x = self.features[0](x)
        s0 = x.permute(0, 3, 1, 2).contiguous()
        x = self.features[1](x)
        e1 = x.permute(0, 3, 1, 2).contiguous()
        x = self.features[2](x)
        x = self.features[3](x)
        e2 = x.permute(0, 3, 1, 2).contiguous()
        x = self.features[4](x)
        x = self.features[5](x)
        e3 = x.permute(0, 3, 1, 2).contiguous()
        x = self.features[6](x)
        x = self.features[7](x)
        e4 = x.permute(0, 3, 1, 2).contiguous()
        return s0, e1, e2, e3, e4


class BottleneckTransformer(nn.Module):
    def __init__(self, channels=768, grid_size=16, num_layers=4, num_heads=8, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.row_embed = nn.Parameter(torch.zeros(grid_size, channels // 2))
        self.col_embed = nn.Parameter(torch.zeros(grid_size, channels // 2))
        nn.init.trunc_normal_(self.row_embed, std=0.02)
        nn.init.trunc_normal_(self.col_embed, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=channels, nhead=num_heads, dim_feedforward=channels * mlp_ratio,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        B, C, H, W = x.shape
        row_pe = self.row_embed[:H].unsqueeze(1).expand(H, W, -1)
        col_pe = self.col_embed[:W].unsqueeze(0).expand(H, W, -1)
        pos_2d = torch.cat([row_pe, col_pe], dim=-1).reshape(1, H * W, C)
        tokens = x.flatten(2).transpose(1, 2) + pos_2d
        tokens = self.transformer(tokens)
        tokens = self.norm(tokens)
        return tokens.transpose(1, 2).reshape(B, C, H, W)


class LesionFeatureExtractor(nn.Module):
    def __init__(self, out_channels=768, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, out_channels, kernel_size=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )

    def forward(self, prob_map):
        return self.net(prob_map)


class AttentionPoolingHead(nn.Module):
    """Learned attention pooling over Transformer tokens -- replaces
    plain mean pooling used implicitly before."""
    def __init__(self, channels=768):
        super().__init__()
        self.attn_score = nn.Sequential(nn.Linear(channels, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, tokens):
        scores = self.attn_score(tokens)
        weights = torch.softmax(scores, dim=1)
        return (tokens * weights).sum(dim=1)


class MetaEncoder(nn.Module):
    def __init__(self, meta_dim=12, out_dim=768):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(meta_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(32, 64), nn.LayerNorm(64), nn.GELU(),
        )
        self.proj = nn.Linear(64, out_dim)

    def forward(self, meta):
        return self.proj(self.mlp(meta))


class GatedMetaFusion(nn.Module):
    """visual + gate * meta -- if META isn't useful for a given sample,
    the learned gate can suppress it toward zero, rather than forcing
    every sample to use it via naive concatenation."""
    def __init__(self, embed_dim=768):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, embed_dim), nn.Sigmoid(),
        )

    def forward(self, visual_feat, meta_feat):
        combined = torch.cat([visual_feat, meta_feat], dim=1)
        gate = self.gate(combined)
        return visual_feat + gate * meta_feat


class ClassificationHead(nn.Module):
    """Visual (attention-pooled Transformer + EX + SE) fused with
    gated META, then classified. Unlike the earlier plain-concat
    version, META here is gated and only ever ADDS to the visual
    representation, never replaces or dilutes it via concatenation
    dimension growth."""
    def __init__(self, channels=768, num_classes=5):
        super().__init__()
        # Project the 3-way concatenation (transformer+EX+SE) down to `channels`
        # so it matches META's dimensionality for gated fusion.
        self.visual_proj = nn.Sequential(
            nn.Linear(channels * 3, channels), nn.LayerNorm(channels), nn.GELU(),
        )
        self.meta_fusion = GatedMetaFusion(embed_dim=channels)
        self.classifier = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, 256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, transformer_feat, ex_feat, se_feat, meta_feat):
        visual = torch.cat([transformer_feat, ex_feat, se_feat], dim=1)
        visual = self.visual_proj(visual)
        fused = self.meta_fusion(visual, meta_feat)
        return self.classifier(fused)


class JointSegClsNet(nn.Module):
    """M1: segmentation path IDENTICAL to M0. Classification path now
    uses attention pooling + gated META fusion instead of plain
    concatenation."""
    def __init__(self, num_lesion_classes=2, num_dr_classes=5, meta_dim=12, pretrained=True):
        super().__init__()
        self.encoder = SwinEncoder(pretrained=pretrained)

        self.se_stem = SEBlock(96)
        self.se1 = SEBlock(96)
        self.se2 = SEBlock(192)
        self.se3 = SEBlock(384)
        self.se4 = SEBlock(768)

        self.bottleneck_transformer = BottleneckTransformer(channels=768, grid_size=16, num_layers=4, num_heads=8)
        self.attn_pool = AttentionPoolingHead(channels=768)

        self.up4 = UpBlock(in_ch=768, skip_ch=384, out_ch=384)
        self.up3 = UpBlock(in_ch=384, skip_ch=192, out_ch=192)
        self.up2 = UpBlock(in_ch=192, skip_ch=96, out_ch=96)
        self.up1 = UpBlock(in_ch=96, skip_ch=96, out_ch=48)

        self.seg_head = nn.Conv2d(48, num_lesion_classes, kernel_size=1)
        self.aux_seg_head_4 = nn.Conv2d(384, num_lesion_classes, kernel_size=1)
        self.aux_seg_head_3 = nn.Conv2d(192, num_lesion_classes, kernel_size=1)

        self.ex_extractor = LesionFeatureExtractor(out_channels=768)
        self.se_extractor = LesionFeatureExtractor(out_channels=768)
        self.meta_encoder = MetaEncoder(meta_dim=meta_dim, out_dim=768)
        self.cls_head = ClassificationHead(channels=768, num_classes=num_dr_classes)

    def set_encoder_trainable(self, trainable: bool):
        for p in self.encoder.parameters():
            p.requires_grad = trainable

    def forward(self, x, meta):
        # ===== SEGMENTATION PATH: identical to M0, never touched by META =====
        s0, e1, e2, e3, e4 = self.encoder(x)
        s0 = self.se_stem(s0); e1 = self.se1(e1); e2 = self.se2(e2)
        e3 = self.se3(e3); e4 = self.se4(e4)

        e4_context = self.bottleneck_transformer(e4)

        d4 = self.up4(e4_context, e3)
        d3 = self.up3(d4, e2)
        d2 = self.up2(d3, e1)
        d1 = self.up1(d2, s0)

        seg_out = self.seg_head(d1)
        seg_out = F.interpolate(seg_out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        aux_out_4 = F.interpolate(self.aux_seg_head_4(d4), size=x.shape[-2:], mode="bilinear", align_corners=False)
        aux_out_3 = F.interpolate(self.aux_seg_head_3(d3), size=x.shape[-2:], mode="bilinear", align_corners=False)

        # ===== CLASSIFICATION PATH: attention pooling + gated META =====
        seg_prob = torch.sigmoid(seg_out)
        ex_prob = seg_prob[:, 0:1]
        se_prob = seg_prob[:, 1:2]

        tokens = e4_context.flatten(2).transpose(1, 2)
        transformer_feat = self.attn_pool(tokens)
        ex_feat = self.ex_extractor(ex_prob)
        se_feat = self.se_extractor(se_prob)
        meta_feat = self.meta_encoder(meta)

        cls_out = self.cls_head(transformer_feat, ex_feat, se_feat, meta_feat)

        return seg_out, cls_out, [aux_out_4, aux_out_3]
