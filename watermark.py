import random
import os
from PIL import Image, ImageDraw, ImageFont

def add_watermark(img, text, font_size, line_spacing=10):
    """Add bottom-right watermark with word-wrap."""
    draw = ImageDraw.Draw(img)
    font_path = None
    possible_fonts = [
        '/mnt/c/Windows/Fonts/arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
    ]
    
    for path in possible_fonts:
        if os.path.exists(path):
            font_path = path
            break
    
    if font_path:
        try:
            font = ImageFont.truetype(font_path, font_size)
            print(f"Loaded font: {os.path.basename(font_path)} ({font_size}px)")
        except Exception as e:
            print(f"Font load failed ({e}); using default.")
            font = ImageFont.load_default()
    else:
        print("No TTF font found. Install via: sudo apt update && sudo apt install fonts-dejavu-core && sudo fc-cache -fv")
        font = ImageFont.load_default()
    
    w, h = img.size
    margin = int(min(w, h) * 0.03)
    max_width = w - 4 * margin
    available_height = int(h * 0.12)
    words = text.split()
    lines = []
    current_line = []
    
    for word in words:
        test_line = ' '.join(current_line + [word])
        bbox = draw.textbbox((0, 0), test_line, font=font)
        test_width = bbox[2] - bbox[0]
        if test_width <= max_width:
            current_line.append(word)
        else:
            if current_line:
                lines.append(' '.join(current_line))
            current_line = [word]
    
    if current_line:
        lines.append(' '.join(current_line))
    if not lines:
        lines = [text]
    
    line_height = font_size + line_spacing
    total_height = len(lines) * line_height - line_spacing
    if total_height > available_height:
        scale_factor = available_height / total_height
        new_font_size = max(48, int(font_size * scale_factor * 0.85))
        print(f"Quote too tall; scaling font to {new_font_size}px")
        if font_path:
            try:
                font = ImageFont.truetype(font_path, new_font_size)
            except:
                font = ImageFont.load_default()
        line_height = new_font_size + line_spacing
        lines = []
        current_line = []
        for word in words:
            test_line = ' '.join(current_line + [word])
            bbox = draw.textbbox((0, 0), test_line, font=font)
            test_width = bbox[2] - bbox[0]
            if test_width <= max_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
        if current_line:
            lines.append(' '.join(current_line))
        total_height = len(lines) * line_height - line_spacing
    
    start_y = h - total_height - 3 * margin
    current_y = max(0, start_y)
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        text_w = bbox[2] - bbox[0]
        x = max(margin, w - text_w - 3 * margin)
        draw.text((x, current_y), line, fill='cyan', font=font)
        current_y += line_height
    
    print(f"Watermark: {len(lines)} lines, height={total_height}px, margin={margin}px")
    return img

def load_quotes(quote_file):
    """Load cyberpunk quotes from file."""
    try:
        with open(quote_file, 'r', encoding='utf-8') as f:
            quotes = [line.strip() for line in f if line.strip()]
            print(f"Loaded {len(quotes)} cyberpunk quotes")
            return quotes
    except FileNotFoundError:
        print("No cyberpunk_quotes.txt; using default.")
        return ["Blazed by Grok"]
