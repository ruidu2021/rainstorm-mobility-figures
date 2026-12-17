
"""Assemble the five original case graphics into manuscript Figs. 4 and 5."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DPI = 600
WIDTH = 4251
MARGIN = 84


def panel(path, height_mm, letter_positions, font_path):
    with Image.open(path) as source:
        out = source.convert('RGB')
    if out.width != WIDTH:
        raise ValueError(f'{path.name} must be the original 4251-pixel-wide panel.')
    labels = ImageDraw.Draw(out)
    font = ImageFont.truetype(str(font_path), round(10 * DPI / 72))
    for letter, x_mm, y_mm in letter_positions:
        x = round(x_mm * out.width / 180)
        y = round((1 - y_mm / height_mm) * out.height)
        labels.rectangle((x - 8, y - 58, x + 96, y + 56), fill='white')
        labels.text((x, y), letter, font=font, fill='black', anchor='lm')
    mask = out.convert('L').point(lambda value: 255 if value < 244 else 0)
    _, top, _, bottom = mask.getbbox()
    return out.crop((0, max(0, top - 24), out.width, min(out.height, bottom + 26)))


def rescale(image, width):
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def assemble(groups, path, font_path):
    heading_height, after = 133, 73
    height = sum(heading_height + max(p.height for p in panels) + after
                 for _, panels in groups) + MARGIN
    canvas = Image.new('RGB', (WIDTH, height), 'white')
    draw = ImageDraw.Draw(canvas)
    heading_font = ImageFont.truetype(str(font_path), round(8.5 * DPI / 72))
    y = 28
    for heading, panels in groups:
        draw.text((MARGIN, y + 36), heading, fill='#252525', font=heading_font, anchor='lt')
        y += heading_height
        row_width = sum(p.width for p in panels) + MARGIN * (len(panels) - 1)
        x = (WIDTH - row_width) // 2
        for p in panels:
            canvas.paste(p, (x, y))
            x += p.width + MARGIN
        y += max(p.height for p in panels) + after
    canvas.save(path, dpi=(DPI, DPI), optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panels', type=Path, help='Directory of the five original panel PNGs.')
    parser.add_argument('output', type=Path)
    parser.add_argument('--bold-font', required=True, type=Path, help='Path to Arial Bold.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    labels = [
        ('china.png', 121, []),
        ('seoul_hourly.png', 121, [('c', 3, 116.5), ('d', 3, 49.5)]),
        ('seoul_daily.png', 154, [('e', 3, 149), ('f', 3, 68)]),
        ('london.png', 168, []),
        ('new_york.png', 132, [('d', 4, 127), ('e', 72, 127), ('f', 4, 53.9), ('g', 104, 53.9)]),
    ]
    china, seoul_hourly, seoul_daily, london, new_york = [
        panel(args.panels / file_name, height, letters, args.bold_font)
        for file_name, height, letters in labels
    ]
    available = WIDTH - 2 * MARGIN
    half = (available - MARGIN) // 2
    fig4 = [
        ('China', [rescale(china, available)]),
        ('Seoul', [rescale(seoul_hourly, half), rescale(seoul_daily, half)]),
    ]
    fig5 = [
        ('London', [rescale(london, round(WIDTH * .80))]),
        ('New York', [rescale(new_york, round(WIDTH * .91))]),
    ]
    assemble(fig4, args.output / 'Fig_4.png', args.bold_font)
    assemble(fig5, args.output / 'Fig_5.png', args.bold_font)


if __name__ == '__main__':
    main()
