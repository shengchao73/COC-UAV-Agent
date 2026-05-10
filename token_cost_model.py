# -*- coding: utf-8 -*-
"""
大模型 Token 消耗 & 费用计算模型
=================================
方案A：无限累加 vs 方案B：滑动窗口(5轮)
"""

INPUT_PRICES = [
    (0, 32_000, 1.0, "0~32K"),
    (32_000, 128_000, 1.5, "32K~128K"),
    (128_000, 256_000, 3.0, "128K~256K"),
]

OUTPUT_PRICES = [
    (0, 32_000, 10.0, "0~32K"),
    (32_000, 128_000, 15.0, "32K~128K"),
    (128_000, 256_000, 30.0, "128K~256K"),
]

MAX_CONTEXT = 256_000


def get_price(tokens, price_table):
    for low, high, price, _ in price_table:
        if low < tokens <= high:
            return price
    return price_table[-1][2]


def get_tier_name(tokens, price_table):
    for low, high, _, name in price_table:
        if low < tokens <= high:
            return name
    return price_table[-1][3]


def calc_round_cost(input_tokens, output_tokens):
    inp_price = get_price(input_tokens, INPUT_PRICES)
    out_price = get_price(output_tokens, OUTPUT_PRICES)
    inp_tier = get_tier_name(input_tokens, INPUT_PRICES)
    out_tier = get_tier_name(output_tokens, OUTPUT_PRICES)

    input_cost = (input_tokens / 1_000_000) * inp_price
    output_cost = (output_tokens / 1_000_000) * out_price

    return input_cost, output_cost, inp_price, out_price, inp_tier, out_tier


def simulate_plan_a(max_rounds=100):
    """
    方案A：每轮+25129token，上下文无限累加，输出500token
    超256K时自动遗忘最早部分
    """
    results = []

    for n in range(1, max_rounds + 1):
        history = (n - 1) * (25_129 + 500)
        current_input = 25_129
        total_input = history + current_input

        capped_input = min(total_input, MAX_CONTEXT)
        output_tokens = 500

        inp_cost, out_cost, inp_price, out_price, inp_tier, out_tier = \
            calc_round_cost(capped_input, output_tokens)

        results.append({
            'round': n,
            'input_sent': capped_input,
            'input_uncapped': total_input,
            'input_tier': inp_tier,
            'inp_price': inp_price,
            'inp_cost': round(inp_cost, 6),
            'output': output_tokens,
            'out_tier': out_tier,
            'out_price': out_price,
            'out_cost': round(out_cost, 6),
            'round_cost': round(inp_cost + out_cost, 6),
            'cumulative': round(inp_cost + out_cost, 6),
        })

    # 计算累计值
    cum = 0.0
    for r in results:
        cum += r['round_cost']
        r['cumulative'] = round(cum, 6)

    return results


def simulate_plan_b(max_rounds=100):
    """
    方案B：每轮+11569token，只记录最近5轮，输出500token
    """
    WINDOW = 5
    results = []
    window_tokens = 11_569 + 500

    for n in range(1, max_rounds + 1):
        rounds_in_window = min(n - 1, WINDOW)
        history = rounds_in_window * window_tokens
        current_input = 11_569
        total_input = history + current_input

        capped_input = min(total_input, MAX_CONTEXT)
        output_tokens = 500

        inp_cost, out_cost, inp_price, out_price, inp_tier, out_tier = \
            calc_round_cost(capped_input, output_tokens)

        results.append({
            'round': n,
            'input_sent': capped_input,
            'input_uncapped': total_input,
            'input_tier': inp_tier,
            'inp_price': inp_price,
            'inp_cost': round(inp_cost, 6),
            'output': output_tokens,
            'out_tier': out_tier,
            'out_price': out_price,
            'out_cost': round(out_cost, 6),
            'round_cost': round(inp_cost + out_cost, 6),
            'cumulative': round(inp_cost + out_cost, 6),
        })

    cum = 0.0
    for r in results:
        cum += r['round_cost']
        r['cumulative'] = round(cum, 6)

    return results


def print_table(results_a, results_b, rounds=20):
    header = (
        f"{'轮次':>5} | {'方案A 输入':>14} | {'单价':>6} | {'单轮费用':>10} | {'累计费用':>10} | "
        f"{'方案B 输入':>14} | {'单价':>6} | {'单轮费用':>10} | {'累计费用':>10} | {'累计差额':>10}"
    )
    sep = "-" * len(header)

    print(f"\n{'=' * 85}")
    print("轮次明细对比（前{}轮）".format(rounds))
    print(f"{'=' * 85}")
    print(header)
    print(sep)

    for i in range(min(rounds, len(results_a))):
        a = results_a[i]
        b = results_b[i]
        diff = round(a['cumulative'] - b['cumulative'], 4)
        line = (
            f"{a['round']:>5} | "
            f"{a['input_sent']:>8,}/ {a['input_tier']:>6} | "
            f"{a['inp_price']:>4.1f}元 | "
            f"{a['round_cost']:>8.4f}元 | "
            f"{a['cumulative']:>8.4f}元 | "
            f"{b['input_sent']:>8,}/ {b['input_tier']:>6} | "
            f"{b['inp_price']:>4.1f}元 | "
            f"{b['round_cost']:>8.4f}元 | "
            f"{b['cumulative']:>8.4f}元 | "
            f"{diff:>+8.4f}元"
        )
        print(line)

    print(sep)

    fa = results_a[-1]
    fb = results_b[-1]
    total_savings = fa['cumulative'] - fb['cumulative']
    save_pct = (1 - fb['cumulative'] / fa['cumulative']) * 100 if fa['cumulative'] > 0 else 0

    print(f"\n{'=' * 85}")
    print(f"== 运行 {len(results_a)} 轮后总费用对比 ==")
    print(f"   方案A(无限累加)  累计 {fa['cumulative']:.4f}元")
    print(f"   方案B(滑动窗口5) 累计 {fb['cumulative']:.4f}元")
    print(f"   节省             {total_savings:.4f}元  ({save_pct:.2f}%)")
    print(f"{'=' * 85}")


def print_milestones(results_a, results_b):
    print(f"\n{'-' * 60}")
    print("== 关键里程碑 ==")
    print(f"{'-' * 60}")

    for label, results in [("方案A", results_a), ("方案B", results_b)]:
        print(f"\n>> {label}：")
        prev_tier = None
        for r in results[:60]:
            tier = r['input_tier']
            if tier != prev_tier:
                print(f"   第{r['round']:>3}轮 -> 输入{r['input_sent']:>8,}T -> [{tier}]  {r['inp_price']}元/百万")
                prev_tier = tier
            if r['input_sent'] >= 256_000:
                print(f"   第{r['round']:>3}轮 -> 到达256K上限！之后输入稳定在256K")
                break


def main():
    print(f"{'#' * 60}")
    print(f"  大模型 Token 消耗 & 费用计算模型")
    print(f"{'#' * 60}")

    print(f"\n== 模型参数 ==")
    print(f"   上下文窗口: 256K Token")
    print(f"   超出上限 -> 自动遗忘最早部分")

    print(f"\n== 方案对比 ==")
    print(f"   [方案A] 每轮+25,129T | 上下文无限累加 | 输出~500T")
    print(f"   [方案B] 每轮+11,569T | 仅保留最近5轮  | 输出~500T")

    print(f"\n== 收费价格（每百万Token）==")
    print(f"   输入: 0~32K 1元 | 32K~128K 1.5元 | 128K~256K 3元")
    print(f"   输出: 0~32K 10元 | 32K~128K 15元 | 128K~256K 30元")

    results_a = simulate_plan_a(100)
    results_b = simulate_plan_b(100)

    print_table(results_a, results_b, rounds=20)
    print_milestones(results_a, results_b)

    # 数学分析
    print(f"\n{'-' * 60}")
    print("== 数学推导 ==")
    print(f"{'-' * 60}")

    print(f"\n>> 方案A -- 拐点分析")
    n_boundary = (MAX_CONTEXT + 500) / 25_629
    print(f"   理论拐点轮次: n = (256000 + 500) / 25629 = {n_boundary:.2f}")
    for r in results_a:
        if r['input_uncapped'] >= MAX_CONTEXT and r['input_sent'] >= MAX_CONTEXT:
            print(f"   实际拐点: 第{r['round']}轮")
            print(f"   输入截断前: {r['input_uncapped']:,} T, 截断后: {r['input_sent']:,} T")
            print(f"   此时输入费用: {r['inp_price']}元/百万, 单轮费用: {r['round_cost']:.4f}元")
            break
    print(f"   稳定后单轮费用: {results_a[-1]['round_cost']:.6f}元")
    print(f"   100轮累计: {results_a[-1]['cumulative']:.4f}元")

    print(f"\n>> 方案B -- 稳定状态分析")
    print(f"   每轮窗口大小: 5 x (11569 + 500) = {5 * (11569 + 500):,} T (历史)")
    print(f"   稳定后每轮输入: {5 * (11569 + 500) + 11569:,} T")
    for r in results_b:
        if r['round'] == 5:
            print(f"   第5轮(窗口填满): 输入 {r['input_sent']:,} T")
        if r['round'] == 6:
            print(f"   第6轮起完全稳定: 输入 {r['input_sent']:,} T/轮")
            print(f"   稳定后单轮费用: {r['round_cost']:.4f}元")
            break
    print(f"   100轮累计: {results_b[-1]['cumulative']:.4f}元")

    # 多轮次总结
    print(f"\n{'-' * 60}")
    print("== 多轮次费用总结 ==")
    print(f"{'-' * 60}")
    for rnd in [10, 30, 50, 100]:
        a_r = results_a[rnd - 1]
        b_r = results_b[rnd - 1]
        diff = a_r['cumulative'] - b_r['cumulative']
        pct = (1 - b_r['cumulative'] / a_r['cumulative']) * 100
        print(f"   {rnd:>3}轮 | 方案A: {a_r['cumulative']:<8.4f}元 | 方案B: {b_r['cumulative']:<8.4f}元 | 节省: {diff:<8.4f}元 ({pct:.1f}%)")


if __name__ == '__main__':
    main()
