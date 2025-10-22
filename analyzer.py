import torch
import torch.nn.functional as F

def analyze_image(img_tensor, device):
    """Analyze image on GPU: brightness, contrast, dominant color, edge density."""
    img_tensor = img_tensor.to(device)  # (C, H, W), float32, [0,1]
    
    # Mean brightness (average pixel intensity across channels)
    mean_brightness = torch.mean(img_tensor)
    
    # Contrast (standard deviation of pixel intensities)
    contrast = torch.std(img_tensor)
    
    # Dominant color (average RGB, scaled to 0-255)
    rgb_mean = torch.mean(img_tensor, dim=(1, 2)) * 255
    dominant_color = [int(val.item()) for val in rgb_mean]
    
    # Edge density (Sobel filter, same as neon effect)
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3)
    gray = img_tensor.mean(dim=0, keepdim=True)  # Grayscale
    edge_x = F.conv2d(gray, sobel_x, padding=1)
    edge_y = F.conv2d(gray, sobel_y, padding=1)
    edges = torch.sqrt(edge_x**2 + edge_y**2)
    edge_density = torch.mean(edges).item()
    
    return {
        'mean_brightness': mean_brightness.item(),
        'contrast': contrast.item(),
        'dominant_color': dominant_color,
        'edge_density': edge_density
    }
