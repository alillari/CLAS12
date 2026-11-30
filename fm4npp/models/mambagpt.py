import torch
import torch.nn as nn
import torch.nn.functional as F

from fm4npp.models.mamba_config import build_mamba_block
from fm4npp.models.embed import *
from fm4npp.models.rmsnorm import RMSNorm


class MambaGPT(nn.Module):
    def __init__(self, embed_dim=512, num_layers=12, d_state=64, d_conv=4, expand=2, klen=10, dropout = 0.2, embed_method='add', pe_method = 'nerf', pos_dim=3, aux_dim=4, *, block_kwargs=None, block_version="mamba2", output_dim=None):
        super().__init__()
        assert embed_method in ['concat', 'add', 'pos_only', 'pos_plus_aux']
        self.embed_dim = embed_dim
        self.backbone_version = block_version
        
        if embed_method == 'concat':
            Embedder = EmbedderConcat
        elif embed_method == 'pos_only':
            Embedder = EmbedderPosOnly
        elif embed_method == 'pos_plus_aux':
            self.embedder = EmbedderPosPlusAux(
                pe_method=pe_method,
                embed_dim=embed_dim,
                pos_dim=pos_dim,
                aux_dim=aux_dim,
                learnable_projection=False,
            )
        else:
            Embedder = EmbedderAdd
        if embed_method != 'pos_plus_aux':
            self.embedder = Embedder(pe_method = pe_method, embed_dim = embed_dim, learnable_projection = False)
        
        self.mamba_layers = nn.ModuleList(
            [nn.Sequential(RMSNorm(embed_dim), 
                           build_mamba_block(block_version, d_model=embed_dim, d_state=d_state,
                                             d_conv=d_conv, expand=expand, block_kwargs=block_kwargs),
                           nn.Dropout(dropout)) 
             for _ in range(num_layers)]
        )
        self.output_layer = nn.Linear(embed_dim, klen * 3 if output_dim is None else output_dim)
        self.norm = RMSNorm(embed_dim)

    def change_maskval(self, x, init_val = -100, target_val = 0):
        out = x.clone()
        out[out == init_val] = target_val
        return out
        
    def forward(self, x, return_z=False, *, return_final=False):
        if return_z and return_final:
            raise ValueError("Choose residual states or the final normalized state")
        in_scale, out_scale = 1.0, 1.0
        x = self.change_maskval(x) # for training stability
        x, pos = self.embedder(x)  # Add slight noise
        
        x = x * in_scale
        feature = []
        # feature = 0
        for layer in self.mamba_layers:
            z = layer(x)
            x = z + x
            # Downstream feature policy: expose accumulated residual states.
            # Capturing z instead exposes only the block's residual update.
            # This choice leaves pretraining predictions unchanged, but adapters
            # trained with one feature policy are not interchangeable with the other.
            if return_z:
                feature.append(x)
            
        if return_z:
            return None, feature, pos
        x = self.norm(x)
        if return_final:
            return x
        return self.output_layer(x) * out_scale


class Mamba1GPT(nn.Module):
    def __init__(self, embed_dim=512, num_layers=12, d_state=64, d_conv=4, expand=2, klen=10, dropout = 0.2, embed_method='add', pe_method = 'nerf', pos_dim=3, aux_dim=4, *, block_kwargs=None):
        super().__init__()
        assert embed_method in ['concat', 'add', 'pos_only', 'pos_plus_aux']
        self.embed_dim = embed_dim
        self.backbone_version = "mamba1"
        if embed_method == 'concat':
            Embedder = EmbedderConcat
        elif embed_method == 'pos_only':
            Embedder = EmbedderPosOnly
        elif embed_method == 'pos_plus_aux':
            self.embedder = EmbedderPosPlusAux(
                pe_method=pe_method,
                embed_dim=embed_dim,
                pos_dim=pos_dim,
                aux_dim=aux_dim,
                learnable_projection=False,
            )
        else:
            Embedder = EmbedderAdd
        if embed_method != 'pos_plus_aux':
            self.embedder = Embedder(pe_method = pe_method, embed_dim = embed_dim, learnable_projection = False)
        self.mamba_layers = nn.ModuleList(
            [nn.Sequential(RMSNorm(embed_dim), 
                           build_mamba_block("mamba1", d_model=embed_dim, d_state=d_state,
                                             d_conv=d_conv, expand=expand, block_kwargs=block_kwargs),
                           nn.Dropout(dropout)) 
             for _ in range(num_layers)]
        )
        self.output_layer = nn.Linear(embed_dim, klen * 3)
        self.norm = RMSNorm(embed_dim)
 
    def change_maskval(self, x, init_val = -100, target_val = 0):
        out = x.clone()
        out[out == init_val] = target_val
        return out
    def forward(self, x, return_z=False, *, return_final=False):
        if return_z and return_final:
            raise ValueError("Choose residual states or the final normalized state")
        in_scale, out_scale = 1.0, 1.0
        x = self.change_maskval(x) # for training stability
        x, pos = self.embedder(x)  # Add slight noise
        x = x * in_scale
        feature = []
        for layer in self.mamba_layers:
            z = layer(x)
            x = z + x
            # Downstream feature policy: expose accumulated residual states.
            # Capturing z instead exposes only the block's residual update.
            # This choice leaves pretraining predictions unchanged, but adapters
            # trained with one feature policy are not interchangeable with the other.
            if return_z:
                feature.append(x)
        if return_z:
            return None, feature, pos
        x = self.norm(x)
        if return_final:
            return x
        return self.output_layer(x) * out_scale


class Mamba3GPT(MambaGPT):
    """Mamba3 SISO with the same token/feature contract as Mamba1GPT/MambaGPT."""

    def __init__(self, embed_dim=512, num_layers=12, d_state=128, d_conv=4,
                 expand=2, klen=10, dropout=0.2, embed_method="add",
                 pe_method="nerf", pos_dim=3, aux_dim=4, *, block_kwargs=None, output_dim=None):
        super().__init__(embed_dim, num_layers, d_state, d_conv, expand, klen,
                         dropout, embed_method, pe_method, pos_dim, aux_dim,
                         block_version="mamba3", block_kwargs=block_kwargs, output_dim=output_dim)
