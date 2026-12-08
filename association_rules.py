import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from apriori import (
    COLORS, apriori, chart_axes, load_baskets, save_svg, svg_text, write_itemsets,
)


ROOT = Path(__file__).resolve().parent
MAIN_THRESHOLDS = (25, 30, 35, 40, 45, 50, 55)
CONTROL_THRESHOLDS = (70, 75, 80, 85, 90, 95)


@dataclass(frozen=True)
class Rule:
    antecedent: tuple[str, ...]
    consequent: tuple[str, ...]
    joint_count: int
    antecedent_count: int

    @property
    def label(self):
        return f"{' + '.join(self.antecedent)} → {' + '.join(self.consequent)}"

    @property
    def size(self):
        return len(self.antecedent) + len(self.consequent)


def find_rules(itemsets, min_confidence, max_items=None):
    """itemsets содержит все частые наборы и их абсолютные поддержки."""
    confidence = Fraction(min_confidence)
    if not 0 <= confidence <= 100:
        raise ValueError("Достоверность должна быть от 0 до 100%.")
    # Сравнение целых чисел сохраняет точную границу включения.
    left = 100 * confidence.denominator
    right = confidence.numerator
    result = []
    for items, joint_count in itemsets.items():
        if max_items is not None and len(items) > max_items:
            continue
        for size in range(1, len(items)):
            for antecedent in combinations(items, size):
                antecedent_count = itemsets[antecedent]
                if joint_count * left >= antecedent_count * right:
                    antecedent_items = set(antecedent)
                    consequent = tuple(item for item in items if item not in antecedent_items)
                    result.append(Rule(antecedent, consequent, joint_count, antecedent_count))
    return result


def sort_rules(rules, order):
    if order == "support":
        return sorted(rules, key=lambda rule: (-rule.joint_count, rule.antecedent, rule.consequent))
    return sorted(rules, key=lambda rule: (rule.antecedent, rule.consequent))


def decimal(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def save_rules(path, rules, basket_count, order):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Правило", "Поддержка, %", "Достоверность, %",
                         "Корзин с обеими частями", "Корзин с антецедентом", "Товаров"])
        for rule in sort_rules(rules, order):
            writer.writerow([rule.label, decimal(100 * rule.joint_count / basket_count),
                             decimal(100 * rule.joint_count / rule.antecedent_count),
                             rule.joint_count, rule.antecedent_count, rule.size])


def benchmark(itemsets, thresholds, repeats, max_items):
    rows = []
    for threshold in thresholds:
        rules = find_rules(itemsets, threshold, max_items)  # Прогрев.
        elapsed = []
        for _ in range(repeats):
            start = perf_counter_ns()
            measured_rules = find_rules(itemsets, threshold, max_items)
            elapsed.append((perf_counter_ns() - start) / 1_000)
            del measured_rules
        rows.append((threshold, median(elapsed), rules))
    return rows


def draw_chart(path, rows, support, repeats, counts=False):
    title = "Количество ассоциативных правил" if counts else "Время поиска ассоциативных правил"
    values = [len(rules) if counts else duration for _, duration, rules in rows]
    y_label = "Количество правил" if counts else f"Медиана из {repeats} запусков, мкс"
    parts, (left, right, bottom), y = chart_axes(
        title, f"{y_label}  ·  Минимальная поддержка {support:g}%", values, integers=counts,
    )
    span = (right - left) / len(rows)
    points = []
    for index, ((threshold, _, _), value) in enumerate(zip(rows, values)):
        x = left + span * (index + 0.5)
        height = y(value)
        points.append((x, height))
        parts.append(svg_text(x, bottom + 30, f"{threshold}%"))
        if counts:
            parts.append(f'<rect x="{x - 24}" y="{height}" width="48" height="{bottom - height}" '
                         f'fill="{COLORS[2]}" />')
    if not counts:
        coords = " ".join(f"{x},{height}" for x, height in points)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{COLORS[0]}" stroke-width="3" />')
        for x, height in points:
            parts.append(f'<circle cx="{x}" cy="{height}" r="5" fill="{COLORS[0]}" />')
    for (x, height), value in zip(points, values):
        parts.append(svg_text(x, height - 11, str(value) if counts else decimal(value, 1), size=14))
    parts.append(svg_text((left + right) / 2, 505, "Минимальная достоверность"))
    save_svg(path, parts)


def run_series(output, baskets, repeats, order, max_items, support, thresholds, prefix):
    itemsets = apriori(baskets, support)
    rows = benchmark(itemsets, thresholds, repeats, max_items)
    with (output / f"{prefix}_experiments.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Поддержка, %", "Достоверность, %", "Правил", "Медиана, мкс"])
        for threshold, duration, rules in rows:
            writer.writerow([support, threshold, len(rules), decimal(duration, 3)])
            save_rules(output / f"{prefix}_rules_{threshold}.csv", rules, len(baskets), order)
            print(f"Поддержка {support}% | достоверность {threshold}% | "
                  f"правил {len(rules)} | {duration:.1f} мкс")
    draw_chart(output / f"{prefix}_runtime.svg", rows, support, repeats)
    draw_chart(output / f"{prefix}_count.svg", rows, support, repeats, counts=True)
    return itemsets


def main():
    parser = argparse.ArgumentParser(description="Частые наборы и ассоциативные правила.")
    parser.add_argument("--data", type=Path, default=ROOT / "baskets.csv")
    parser.add_argument("--support", type=Fraction, help="Минимальная поддержка в процентах")
    parser.add_argument("--confidence", type=Fraction, help="Минимальная достоверность в процентах")
    parser.add_argument("--order", choices=("support", "lex"), default="support")
    parser.add_argument("--max-items", type=int, help="Предел числа товаров в обеих частях правила")
    parser.add_argument("--repeats", type=int, default=101, help="Число замеров на порог")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должен быть положительным")
    if args.max_items is not None and args.max_items < 2:
        parser.error("--max-items должен быть не меньше 2")
    if (args.support is None) != (args.confidence is None):
        parser.error("--support и --confidence задаются вместе")
    try:
        baskets = load_baskets(args.data)
        args.output.mkdir(parents=True, exist_ok=True)
        print(f"Корзин: {len(baskets)}")
        if args.support is not None:
            itemsets = apriori(baskets, args.support)
            rules = find_rules(itemsets, args.confidence, args.max_items)
            write_itemsets(args.output / "itemsets.csv", itemsets, len(baskets), args.order)
            save_rules(args.output / "rules.csv", rules, len(baskets), args.order)
            for rule in sort_rules(rules, args.order)[:10]:
                print(f"{rule.label} | поддержка {decimal(100 * rule.joint_count / len(baskets), 2)}% "
                      f"| достоверность {decimal(100 * rule.joint_count / rule.antecedent_count, 2)}%")
            print(f"Всего правил: {len(rules)}. Полный список в rules.csv.")
        else:
            itemsets = run_series(args.output, baskets, args.repeats, args.order, args.max_items,
                                  1, MAIN_THRESHOLDS, "main")
            run_series(args.output, baskets, args.repeats, args.order, args.max_items,
                       10, CONTROL_THRESHOLDS, "control")
            examples = find_rules(itemsets, 45, min(args.max_items or 7, 7))
            save_rules(args.output / "rules_up_to_7.csv", examples, len(baskets), args.order)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Файлы сохранены в {args.output.resolve()}")


if __name__ == "__main__":
    main()
