import math

import torch
import torch.nn.functional as F


def unproject(depth, intrinsics, camera_to_world):
    """depth [V,H,W] in metres; K [V,3,3]; c2w [V,4,4]."""
    views, height, width = depth.shape
    if intrinsics.shape != (views, 3, 3) or camera_to_world.shape != (views, 4, 4):
        raise ValueError("Invalid camera shapes")
    y, x = torch.meshgrid(torch.arange(height, device=depth.device),
                          torch.arange(width, device=depth.device), indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), -1).to(depth)
    rays = torch.einsum("vij,hwj->vhwi", torch.linalg.inv(intrinsics.to(depth)), pixels)
    camera = rays * depth[..., None]
    world = torch.einsum("vij,vhwj->vhwi", camera_to_world[:, :3, :3].to(depth), camera)
    world = world + camera_to_world[:, None, None, :3, 3].to(depth)
    valid = torch.isfinite(depth) & (depth > 0) & torch.isfinite(world).all(-1)
    return torch.where(valid[..., None], world, 0), valid


def pool_coordinates(xyz, valid, grid_hw):
    """Pool already aligned/resized view geometry to *merged* visual grid.

    Caller must use the same resize/crop as the processor. No inferred camera resize.
    """
    xyz = xyz.permute(0, 3, 1, 2)
    mask = valid[:, None].to(xyz)
    mass = F.adaptive_avg_pool2d(mask, grid_hw)
    values = F.adaptive_avg_pool2d(xyz * mask, grid_hw) / mass.clamp_min(1e-8)
    return values.permute(0, 2, 3, 1).reshape(-1, 3), mass.flatten() > 0


def sinusoidal_xyz(xyz, width, valid=None):
    """Parameter-free encoding; frequencies and padding are reproduction choices."""
    bands = math.ceil(width / 6)
    frequencies = torch.exp(torch.linspace(0, -math.log(10000), bands, device=xyz.device))
    angles = xyz.float()[..., :, None] * frequencies
    encoded = torch.stack((angles.sin(), angles.cos()), -1).flatten(-3)[..., :width]
    if valid is not None:
        encoded = encoded * valid[..., None]
    return encoded
