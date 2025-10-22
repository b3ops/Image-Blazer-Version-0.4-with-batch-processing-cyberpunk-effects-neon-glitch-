import torch
import torch.nn.functional as F

def apply_neon_effect(batch_tensor, device, quality=1.0):
    """Apply cyberpunk neon effect: edge glow, vibrant colors, dark background, with adjustable quality."""
    batch_rgb = batch_tensor  # (B, C, H, W), float32, [0,1]
    
    # Boost saturation (scaled by quality)
    r, g, b = batch_rgb[:, 0, :, :], batch_rgb[:, 1, :, :], batch_rgb[:, 2, :, :]
    max_val, _ = torch.max(batch_rgb, dim=1, keepdim=True)
    min_val, _ = torch.min(batch_rgb, dim=1, keepdim=True)
    delta = max_val - min_val
    delta = torch.where(delta < 1e-5, torch.ones_like(delta), delta)
    s = delta / (max_val + 1e-5)
    s = s * 1.5 * min(max(quality, 0.5), 2.0)  # Adjust saturation with quality (0.5 to 2.0)
    s = torch.clamp(s, 0, 1)
    batch_rgb = (batch_rgb - min_val) * s + min_val
    batch_rgb = torch.clamp(batch_rgb, 0, 1)
    
    # Edge detection (Sobel, intensity scaled by quality)
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    gray = batch_rgb.mean(dim=1, keepdim=True)
    edge_x = F.conv2d(gray, sobel_x, padding=1)
    edge_y = F.conv2d(gray, sobel_y, padding=1)
    edges = torch.sqrt(edge_x**2 + edge_y**2)
    edges = torch.clamp(edges, 0, 1) * 2.0 * min(max(quality, 0.5), 2.0)  # Adjust edge intensity
    
    # Neon overlay
    neon_color = torch.tensor([1.0, 0.2, 0.8], device=device).view(1, 3, 1, 1)
    neon_mask = edges * neon_color
    batch_rgb = batch_rgb * (0.6 + 0.2 * (quality - 1.0)) + neon_mask * (0.4 + 0.2 * (quality - 1.0))
    
    # Darken background
    dark_mask = 1 - edges * 0.5 * min(max(quality, 0.5), 2.0)
    batch_rgb = batch_rgb * dark_mask
    batch_rgb = torch.clamp(batch_rgb, 0, 1)
    
    return batch_rgb

def apply_glitch_effect(batch_tensor, device):
    """Apply cyberpunk glitch effect: random pixel shifts and channel distortion."""
    batch_rgb = batch_tensor  # (B, C, H, W), float32, [0,1]
    
    # Random pixel shifts
    batch_size, _, h, w = batch_rgb.shape
    shift = torch.randint(-10, 10, (batch_size, 2), device=device)
    shifted_rgb = torch.zeros_like(batch_rgb)
    for i in range(batch_size):
        dx, dy = shift[i]
        shifted_rgb[i] = torch.roll(batch_rgb[i], shifts=(dx, dy), dims=(1, 2))
    
    # Channel distortion
    channel_idx = torch.randint(0, 3, (batch_size, 1, 1, 1), device=device)
    distortion = torch.ones_like(batch_rgb)
    distortion.scatter_(1, channel_idx, 1.5)
    batch_rgb = shifted_rgb * distortion
    batch_rgb = torch.clamp(batch_rgb, 0, 1)
    
    return batch_rgb

def process_batch(batch, device, effect='neon', quality=1.0):
    """Process batch with selected effect on GPU."""
    valid_batch = [img for img in batch if img is not None]
    if not valid_batch:
        return torch.empty(0)
    batch_tensor = torch.stack(valid_batch).to(device)
    if effect == 'glitch':
        return apply_glitch_effect(batch_tensor, device)
    return apply_neon_effect(batch_tensor, device, quality)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     