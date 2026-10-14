#!/usr/bin/env python3
"""
Markdown 列表符号清理 + 缩进标准化脚本

功能：
    1. 删除行首（允许带前导空格）的特殊列表符号（• ○ § □ ® ◊ 等）。
    2. 按照原始前导空格数映射为 4 空格一级的规范嵌套列表（- 开头）。
    3. 自动把 level=0 且以中文冒号结尾的行转换为 ## 二级标题（--keep-title 可关闭）。
    4. 严格遵守"只改格式和符号，不改任何文字内容"的红线。

用法：
    python cleanup_md_bullets.py --input in.md --output out.md
    python cleanup_md_bullets.py --input in.md                  # in-place 覆盖原文件
    python cleanup_md_bullets.py --input in.md --dry-run        # 预览前30行，不落盘
"""

import argparse
import re
import sys
from collections import Counter
from typing import List, Tuple

# 行首特殊列表符号的正则（出现在前导空白之后、正文之前）
# 设计原则：只匹配"作为项目符号用的符号"，单个、或+空白，尽量不碰正文
BULLET_PATTERN = re.compile(
    r'^\s*'  # 前导空白（先不截），然后在捕获组中找符号
    r'([•●·◦○§¶□■☐®©◊◆▪▫*])'  # 组1 = 单个符号
    r'\s*'  # 符号后面可能带空格/Tab
)

# 纯符号字符集合（用于二次确认，上面的每一个符号都列在这里）
BULLET_CHARS = set('•●·◦○§¶□■☐®©◊◆▪▫*')


def map_spaces_to_level(spaces: int) -> int:
    """根据原始前导空格数映射嵌套 level：4 空格一级，就近取整，兼容 1~3 空格误差。
    0->0, 1~5->1, 6~10->2, 11~14->3, 15~18->4, 19~22->5, 23+->6 (封顶)。"""
    if spaces <= 0:
        return 0
    level = int(round(spaces / 4.0))
    # 极端深嵌套封顶为 6，避免 30+ 层的怪文件生成不可读的列表
    return min(level, 6)


def is_chapter_title_line(text: str) -> bool:
    """判断是否是应该升为 ## 的章标题。level=0 且 以中文冒号"："结尾，且原本不是标准标题。"""
    stripped = text.strip()
    if not stripped:
        return False
    if re.match(r'^#{1,6}\s+', stripped):  # 已经是 markdown 标题
        return False
    if stripped.endswith('：'):
        return True
    return False


def strip_bullet(stripped_body: str) -> Tuple[str, bool]:
    """从正文行的开头（非前导空格的第一个字符位置）删掉一个 bullet 符号。
    返回 (清理后的正文, 是否真的删了符号)。"""
    m = BULLET_PATTERN.match('  ' + stripped_body)
    # 上面 BULLET_PATTERN 写成对整行匹配；更稳的方式：直接判断 stripped_body[0] 是否在 BULLET_CHARS
    if stripped_body and stripped_body[0] in BULLET_CHARS:
        # 删掉第一个字符，然后再剥掉符号后紧邻的 0~3 个空格（防止 - - 两个横杠）
        new_body = stripped_body[1:].lstrip(' \t')
        return new_body, True
    # 另外兼容一种写法：行首出现"§ "这种情况（因为上一步已经是第一个字符在集合里了）
    # 兜底返回
    return stripped_body, False


def process_line(line: str, add_title: bool,
                 stats: Counter, level_offset: int = 0) -> str:
    """处理单行。level_offset=1 表示"正文最小缩进档也作为第0级无序列表（0空格+'-'），用于章标题已独占0档的场景。"""
    stats['total_lines'] += 1
    raw = line.rstrip('\n\r')

    # 空行：保留 1 行空行（统计后由后处理步骤合并多个空行，这里先原样返回）
    if not raw.strip():
        stats['blank_lines'] += 1
        return ''

    orig_spaces = len(raw) - len(raw.lstrip(' \t'))
    stats['orig_spaces'][orig_spaces] += 1

    body_stripped = raw.strip()

    level = max(0, map_spaces_to_level(orig_spaces) - level_offset)

    # step 1: 删行首 bullet 符号（章标题/正文前面的符号都删）
    cleaned_body, removed = body_stripped, False
    if body_stripped and body_stripped[0] in BULLET_CHARS:
        cleaned_body, removed = strip_bullet(body_stripped)
        if removed:
            stats['bullets_removed'] += 1
        else:
            cleaned_body = body_stripped

    # step 2: 拼缩进与符号
    # 章标题判定条件：add_title + 原始无缩进顶行(orig_spaces==0) + 中文冒号结尾 + 原本不是标准markdown标题
    is_real_chapter_title = (
        add_title
        and orig_spaces == 0
        and is_chapter_title_line(cleaned_body)
    )
    if is_real_chapter_title:
        stats['titles_created'] += 1
        return f"## {cleaned_body}"

    if level == 0:
        # level=0 的正文：要么原本是level 1经过offset变0，要么是纯文本。只要cleaned_body原本以符号开头就加'- '
        if removed:
            stats['indents_fixed'] += 1
            return f"- {cleaned_body}"
        return cleaned_body

    # 普通嵌套列表项
    indent = '    ' * level  # 4 空格 / 级
    stats['indents_fixed'] += 1
    return f"{indent}- {cleaned_body}"


def detect_level_offset(raw_lines: List[str], add_title: bool) -> int:
    """扫描全文件，决定是否需要把正文整体缩进层级减1（返回1或0）。
    如果存在"真正的章标题行（orig=0 + 冒号结尾）"并且正文最小orig=4档占比>10%，则返回1。"""
    if not add_title:
        return 0
    has_real_chapter_title = False
    body_spaces: List[int] = []
    for line in raw_lines:
        raw = line.rstrip('\n\r')
        if not raw.strip():
            continue
        orig = len(raw) - len(raw.lstrip(' \t'))
        stripped = raw.strip()
        # 去掉可能存在的前导bullet符号再判定冒号
        if stripped and stripped[0] in BULLET_CHARS:
            stripped = stripped[1:].lstrip()
        if orig == 0 and is_chapter_title_line(stripped):
            has_real_chapter_title = True
        elif (raw.strip()[0] in BULLET_CHARS) and orig > 0:
            body_spaces.append(orig)
    if not has_real_chapter_title or not body_spaces:
        return 0
    min_body = min(body_spaces)
    # 正文最小缩进档正好是4（4±1）→ 章标题占了orig=0档，正文整体-offset=1
    if 3 <= min_body <= 5:
        return 1
    return 0


def squeeze_blank_lines(lines_out: List[str]) -> List[str]:
    """合并连续的多个空行为 1 行；并删文件开头/结尾多余空行。"""
    merged: List[str] = []
    prev_blank = False
    for l in lines_out:
        is_blank = (l == '')
        if is_blank:
            if not prev_blank:
                merged.append('')
            prev_blank = True
        else:
            merged.append(l)
            prev_blank = False
    # 去首尾空行
    while merged and merged[0] == '':
        merged.pop(0)
    while merged and merged[-1] == '':
        merged.pop()
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description='Markdown 列表符号清理+缩进标准化（内容不改）')
    parser.add_argument('--input', required=True, help='输入 md 文件绝对路径')
    parser.add_argument('--output', default=None, help='输出 md 文件绝对路径；默认和 input 相同覆盖')
    parser.add_argument('--dry-run', action='store_true', help='只预览前30行，不写文件')
    parser.add_argument('--keep-title', action='store_true', help='不自动把 level=0 冒号结尾的行升级为 ## 标题')
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output or input_path

    stats: Counter = Counter()
    stats['orig_spaces'] = Counter()  # 子计数器

    # 读取
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            raw_lines = f.readlines()
    except OSError as e:
        print(f"[ERROR] 读取 {input_path} 失败: {e}", file=sys.stderr)
        return 2

    # 先扫描一次，自动判断是否需要把正文整体缩进层级-1（章标题独占0档的情况）
    level_offset = detect_level_offset(raw_lines, add_title=(not args.keep_title))
    if level_offset:
        print(f"[INFO] 检测到章标题格式 + 正文最小缩进档=4 → 正文自动整体 level_offset={level_offset}（与手工规范v1.md一致）")

    # 逐行处理
    processed: List[str] = []
    for line in raw_lines:
        processed.append(process_line(line,
                                      add_title=(not args.keep_title),
                                      stats=stats,
                                      level_offset=level_offset))

    processed = squeeze_blank_lines(processed)

    # 预览 / 落盘
    preview_n = 30
    print('========== 预览前 30 行 ==========')
    for i, l in enumerate(processed[:preview_n], start=1):
        print(f"{i:03d}| {l}")
    if len(processed) > preview_n:
        print(f'... (共 {len(processed)} 行，已省略剩余 {len(processed)-preview_n} 行)')

    # 统计信息
    print('\n========== 处理统计 ==========')
    print(f"总行数:               {stats['total_lines']}")
    print(f"删除的特殊项目符号数:  {stats['bullets_removed']}")
    print(f"调整缩进的列表行:      {stats['indents_fixed']}")
    print(f"自动升级为 ## 标题数:  {stats['titles_created']}")
    print(f"空行数:                {stats['blank_lines']}")
    # orig_spaces 分布
    hist = sorted(stats['orig_spaces'].items(), key=lambda x: x[0])
    if hist:
        print('原始前导空格分布 (空格数:行数) Top 10:')
        for spaces, cnt in hist[:10]:
            bar = '█' * min(cnt, 40)
            print(f"  {spaces:3d} 空格: {cnt:5d} 行 {bar}")

    if args.dry_run:
        print('\n[DRY-RUN] 未写文件，退出。')
        return 0

    # 检查有没有 orig_spaces 取值非常偏门的（非 0/4/8/12/16/20/24/... 档位），告警人工复核
    weird_spaces = [(s, c) for s, c in hist if s % 4 != 0 and s > 0 and (s - 2) % 6 not in (0, 2, 4) and s > 3]
    if weird_spaces:
        print('\n⚠️  WARNING: 发现偏门前导空格档位，请人工抽查对应行：')
        for s, c in weird_spaces[:10]:
            print(f"    orig_spaces={s}, 共 {c} 行")

    # 写出（先写到 .tmp 再 mv，防止中途写坏原文件）
    tmp_path = output_path + '.tmp'
    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(processed) + '\n')
        import os
        os.replace(tmp_path, output_path)
    except OSError as e:
        print(f"[ERROR] 写入 {output_path} 失败: {e}", file=sys.stderr)
        return 3

    print(f"\n✅  已写入: {output_path}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
