import argparse
import csv
import math
from collections import Counter, defaultdict
from fractions import Fraction
from html import escape
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter


PROJECT = Path(__file__).resolve().parent
THRESHOLDS = (1, 3, 5, 10, 15)
COLORS = ("#157a70", "#ba5435", "#465bb0", "#886815", "#8d4984")


def load_baskets(path):
    """Читает корзины без заголовка. Повтор товара в строке учитывается один раз."""
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            with path.open(encoding=encoding, newline="") as file:
                baskets = [
                    basket
                    for row in csv.reader(file, delimiter=",")
                    if (basket := {value.strip() for value in row if value.strip()})
                ]
            break
        except UnicodeDecodeError:
            if encoding == "cp1251":
                raise
    if not baskets:
        raise ValueError("CSV не содержит ни одной непустой корзины.")
    return baskets


def apriori(baskets, support_percent):
    """Возвращает наборы и абсолютную поддержку — количество корзин."""
    if not 0 < support_percent <= 100:
        raise ValueError("Порог поддержки должен быть больше 0 и не выше 100%.")
    min_count = math.ceil(Fraction(support_percent) * len(baskets) / 100)
    transactions = defaultdict(set)
    for number, basket in enumerate(baskets):
        for item in basket:
            transactions[item].add(number)

    level = {(item,): ids for item, ids in transactions.items() if len(ids) >= min_count}
    result = {}
    while level:
        result.update((items, len(ids)) for items, ids in level.items())
        by_prefix = defaultdict(list)
        for items in sorted(level):
            by_prefix[items[:-1]].append(items)

        next_level = {}
        for prefixes in by_prefix.values():
            for left, right in combinations(prefixes, 2):
                candidate = left + right[-1:]
                if any(subset not in level for subset in combinations(candidate, len(left))):
                    continue
                ids = level[left] & level[right]
                if len(ids) >= min_count:
                    next_level[candidate] = ids
        level = next_level
    return result


def write_itemsets(path, itemsets, basket_count, order):
    if order == "support":
        rows = sorted(itemsets.items(), key=lambda row: (-row[1], row[0]))
    else:
        rows = sorted(itemsets.items())
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Набор", "Длина", "Число корзин", "Поддержка, %"])
        for items, count in rows:
            support = f"{100 * count / basket_count:.6f}".replace(".", ",")
            writer.writerow([" | ".join(items), len(items), count, support])


def svg_text(x, y, label, size=15, anchor="middle", color="#24364a"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}">{escape(str(label))}</text>')


def svg_line(x1, y1, x2, y2, color="#dbe4ed"):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" />'


def save_svg(path, parts):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="560" '
           'viewBox="0 0 1000 560" font-family="Segoe UI, Arial, sans-serif">\n'
           '<rect width="1000" height="560" fill="#ffffff" />\n'
           + "\n".join(parts) + "\n</svg>\n")
    path.write_text(svg, encoding="utf-8")


def chart_axes(title, y_title, values, integers=False):
    left, top, right, bottom = 85, 100, 955, 440
    peak = max(values, default=0) or 1
    raw_step = peak / 5
    power = 10 ** math.floor(math.log10(raw_step))
    step = next(power * n for n in (1, 2, 2.5, 5, 10) if power * n >= raw_step)
    if integers:
        step = max(1, math.ceil(step))
    ticks = math.ceil(peak / step)

    def y(value):
        return bottom - (bottom - top) * value / (ticks * step)

    parts = [svg_text(left, 44, title, size=25, anchor="start"),
             svg_text(left, 76, y_title, anchor="start")]
    for index in range(ticks + 1):
        value = index * step
        position = y(value)
        parts.append(svg_line(left, position, right, position))
        parts.append(svg_text(left - 12, position + 5, f"{value:g}".replace(".", ","),
                              anchor="end"))
    parts.append(svg_line(left, top, left, bottom, "#8798a9"))
    parts.append(svg_line(left, bottom, right, bottom, "#8798a9"))
    return parts, (left, right, bottom), y


def plot_runtime(path, times, repeats):
    parts, (left, right, bottom), y = chart_axes(
        "Время поиска частых наборов", f"Медиана из {repeats} запусков, мс", times.values()
    )
    points = []
    min_threshold, max_threshold = min(times), max(times)
    for threshold, elapsed in times.items():
        fraction = (threshold - min_threshold) / (max_threshold - min_threshold)
        x = left + 40 + (right - left - 80) * fraction
        points.append((x, y(elapsed)))
        parts.append(svg_text(x, bottom + 28, f"{threshold}%"))

    coordinates = " ".join(f"{x},{height}" for x, height in points)
    parts.append(f'<polyline points="{coordinates}" fill="none" stroke="{COLORS[0]}" '
                 'stroke-width="3" />')
    for (x, height), elapsed in zip(points, times.values()):
        parts.append(f'<circle cx="{x}" cy="{height}" r="5" fill="{COLORS[0]}"><title>'
                     f'{elapsed:.3f} мс</title></circle>')
        parts.append(svg_text(x, height - 12, f"{elapsed:.2f}".replace(".", ","), size=13))
    parts.append(svg_text((left + right) / 2, 510, "Минимальная поддержка"))
    save_svg(path, parts)


def plot_lengths(path, counts):
    max_length = max((max(counter, default=0) for counter in counts.values()), default=0)
    lengths = range(1, max_length + 1)
    parts, (left, right, bottom), y = chart_axes(
        "Количество частых наборов по длине",
        "Количество наборов",
        (value for counter in counts.values() for value in counter.values()),
        integers=True,
    )
    group_width = (right - left) / max(1, max_length)
    bar_width = min(36, group_width / (len(counts) + 2))
    for length in lengths:
        center = left + (length - 0.5) * group_width
        parts.append(svg_text(center, bottom + 28, length))
        for index, (threshold, counter) in enumerate(counts.items()):
            value = counter[length]
            x = center + (index - len(counts) / 2) * bar_width
            height = y(value)
            parts.append(f'<rect x="{x}" y="{height}" width="{bar_width - 1}" '
                         f'height="{bottom - height}" fill="{COLORS[index]}"><title>'
                         f'Поддержка {threshold}%, длина {length}: {value}</title></rect>')
    parts.append(svg_text((left + right) / 2, 497, "Длина набора, число товаров"))
    for index, threshold in enumerate(counts):
        x = 225 + index * 110
        parts.append(f'<rect x="{x}" y="519" width="16" height="16" fill="{COLORS[index]}" />')
        parts.append(svg_text(x + 24, 532, f"{threshold}%", anchor="start"))
    save_svg(path, parts)


def run_experiments(baskets, order, repeats, output):
    times, counts = {}, {}
    for threshold in THRESHOLDS:
        samples = []
        for _ in range(repeats):
            started = perf_counter()
            itemsets = apriori(baskets, threshold)
            samples.append((perf_counter() - started) * 1000)
        times[threshold] = median(samples)
        counts[threshold] = Counter(map(len, itemsets))
        write_itemsets(output / f"itemsets_{threshold}.csv", itemsets, len(baskets), order)
        print(f"{threshold:2}%  {len(itemsets):5} наборов  {times[threshold]:8.2f} мс")

    lengths = range(1, 1 + max(max(counter, default=0) for counter in counts.values()))
    with (output / "experiments.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Порог, %", "Медиана, мс", "Всего", *(f"Длина {n}" for n in lengths)])
        for threshold, counter in counts.items():
            elapsed = f"{times[threshold]:.3f}".replace(".", ",")
            writer.writerow([threshold, elapsed, sum(counter.values()), *(counter[n] for n in lengths)])
    plot_runtime(output / "runtime.svg", times, repeats)
    plot_lengths(output / "itemset_lengths.svg", counts)


def main():
    parser = argparse.ArgumentParser(description="Поиск частых наборов методом Apriori.")
    parser.add_argument("--data", type=Path, default=PROJECT / "baskets.csv",
                        help="CSV с корзинами без заголовка")
    parser.add_argument("--support", type=Fraction,
                        help="Порог в процентах. Без параметра проводятся все эксперименты")
    parser.add_argument("--order", default="support", choices=("support", "lex"),
                        help="Сортировка по убыванию поддержки или лексикографическая")
    parser.add_argument("--repeats", type=int, default=7,
                        help="Количество замеров для каждого порога в режиме экспериментов")
    parser.add_argument("--output", type=Path, default=PROJECT / "results",
                        help="Каталог результатов")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должен быть не меньше 1")
    if args.support is not None and not 0 < args.support <= 100:
        parser.error("--support должен быть больше 0 и не выше 100")
    try:
        baskets = load_baskets(args.data)
        args.output.mkdir(parents=True, exist_ok=True)
        print(f"Корзин: {len(baskets)}")
        if args.support is None:
            run_experiments(baskets, args.order, args.repeats, args.output)
        else:
            result = apriori(baskets, args.support)
            path = args.output / "itemsets.csv"
            write_itemsets(path, result, len(baskets), args.order)
            print(f"Частых наборов: {len(result)}")
        print(f"Результаты сохранены в {args.output.resolve()}")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
