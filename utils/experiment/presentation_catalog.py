"""P7 图表登记。以研究设计和 2026-12-22 来源核对清单为准，工作号只用于定位。"""

import re

from utils.io import need

FIELDS = (
    "id",
    "location",
    "section",
    "group",
    "kind",
    "work_number",
    "topic",
    "stage",
    "population",
    "source",
    "dependencies",
    "rule",
)
# 保留来源清单次序，按稳定标识关联。编号和展示顺序不是关联键。
_ROWS = """\
joint-sampling|正文|3.4.3|A|图|16|关节频率、冻结权重与实际入选|P0|训练＋测试 C4/C13|训练频率与全精度权重＋distribution.weighted/uniform 各轮 counts、denominator、tvd|b2,distribution|按关节编号联接。左图用训练超阈频率，右图三轮占比等权。逐片段比计划数，不逐点对齐两种抽样
detection-transitions|正文|4.1.1|C|图|D1(a)–(d)|临时填补对可判定范围和检出的影响|P1|测试 C0/1/2/4/5/6|metrics.json 的 figure_a/b、transitions.json 的 figure_c/d、同源 pairs.json|pad-pairs,transitions|Cov 六条件，Rec 三条件。C5/C6 九格各轮按全部偏移点归一，末列减末行还原召回率差
pad-ablation|正文|4.1.2|C|表|D2|PAD 组件消融|P2|测试 C0/3/4/5/6|table_D2、paired、四份独立标定回执|pad-ablation|五条件×四方案，公共掩码逐点一致。C0 无人工偏移，Rec 和 Prec 无定义
threshold-transfer|正文|4.1.3|C|图|D3|阈值敏感性与跨视频迁移|P2|训练 C0＋验证 C0/3/4＋测试 C0/4|levels、figure_D3、transfer.G.videos、upper_reference_pct、lower_reference_pct|alpha-sweep,video-transfer|左侧验证五档。右上测试 C4 按16视频等权，右下训练 C0 的 UAR。与表 D3 汇点方式分开
amplitude-endpoints|正文|4.1.4|C|图|D4|幅度与缺口端点漏检|P2|测试 C8/9/3/10/11/12/4 七档＋C4/5/6|两分支 result.figure、members.jsonl、result.comparisons|amplitude,endpoint-pairs|七档四状态互斥穷尽。C5 与 C6 各按自身端点身份逐点回查 C4
interpolation-errors|正文|4.2.1|D|图|D5|独立插值和回退的候选误差|P3|测试 C5/6|figure_D5 的 a、b、counts 与逐轮明细|interpolation|端点组 O2−O0，回退组 O-FB−O2。固定同轮同位置，分别核分母
candidate-evidence|正文|4.2.2|D|图|D6|三项排序分数与结构证据|P3|测试 C3–7 与 C0/4/5/6|figure_D6a.points、D7、figure_D6b 与 D8|candidate-ranking,structural-coverage|上图三项 ROC-AUC 固定共同集合，缺类同轮均无定义。下图 SEC 分母为全部有效候选
added-evidence|正文|4.2.2|D|表|D8 节选|新增结构证据后的写回|P3|测试 C0/4/5/6|D8.added、delta.umr、delta.nmeoff|structural-coverage|增加头肩虚拟骨段后减加入前。新增证据点次与由此避免修改分列
writeback-effect|正文|4.2.3 B|D|表|D10(a)|全部写回对照完整 SCG|P3|测试 C0/3/4/5/6/7|D10a.input、all、full、umr、nmeoff|writeback|UMR 覆盖全窗未扰动点，偏移误差分母含漏检，用偏移校正骨架
offset-states|正文|4.2.3 B|D|图|D7-1|完整 SCG 九种终态|P3|测试 C5/6|figure_D7_1、state_order、rounds.states|writeback,terminal|九态分别按轮归一点数和残余距离，合计各回查独立总量
selection-quality|正文|4.2.3 C|D|图|D7-2|等量写回的候选质量|P3|测试 C3–7|D10e、figure_D7_2.a/b、eligible_draws、H7b 各对照 joint|selection,h7b|柱按各自有效轮。H7b 另限 0<K<N，至少两轮共同可判断且两项平均差均正才作联合表述
fill-overall|正文|4.3.1|E|表|D11(a)|两种端点来源下的总体误差|P4|测试 C1/2/7/5/6|D11 的 nme_a、nme_b、delta|fill|各自均值只纳入本侧成功且尺度有效的位置，B−A 用共同可评价位置
fill-modified|正文|4.3.1|E|表|D11(b)|使用已修改端点的缺失点|P4|测试 C1/2/7/5/6|D11 的 modified、share、local_valid、local_delta、classes|fill|占比分母取共同填补点。使用修改端点即入组，端点作用相抵仍保留
residual-error|正文|4.3.2|B|表|D14|剩余缺失特征屏蔽|P4|测试 C14，C2/6 视可评价性|D14、D14_notes、bias_rounds、成员 bias 和同版特征参照|rmfm-error|同一可评价分量，轮内先累加误差与分母再求 MAE，轮间等权。开启减关闭，保留值未变项
recognition-main|正文|4.4.2|F|表|59(a)|全条件识别结果|P6|测试 C0–7/13|table59a、records、metrics、sampling_compare|predictions,recognition|九条件，完整减受扰。Clean-Ref 一份，C0 单次。C4 减 C13 按片段另核
recognition-controls|正文|4.4.2|F|表|59(b)|不同输入端处理|P6|测试 C0/1/2/5/6/7|table59b、auxiliary、intervals.json、table59b-pairs.json|predictions,controls,bootstrap|八行按方法和条件联接，完整减该行对照，C5/6 四项区间。C1/2 另核 Mask-Only 减受扰
confusion-c5|正文|4.4.3|F|图|17|C5 群体活动混淆|P6|测试 C5＋原始|figure17、classes、roster、records、scores_by_case|predictions,confusion|原始1份、受扰和完整各3份，逐片段同序、标签一致。八类按行归一再等权
recognition-ablation|正文|4.5.2|F|表|62(a)|四项模块消融|P6|测试 C4/5/6/14|table62、intervals.json、replicates.npz 的视频数及重采样索引|predictions,ablation,bootstrap|八行，完整减消融。与四项对照共享16视频、10000次索引，差值用 pp
module-scope|正文|4.5.2|F|表|62(b)|模块作用范围|P6|测试 C4/5/6/14|table62 各轮 indices、counts、templates|predictions,ablation|与表62(a)同序。local、input、prediction、pf、nf 各自逐轮按片段去重
endpoint-predictions|正文|4.5.3|E|图|18|端点更新与预测|P6|测试 C5/6＋原始|table62 中 OFMR 两行的 figure18a/b、table60、原始、受扰、消融和完整四种预测|predictions,ablation,states,endpoint-impact|端点、人工或原生缺失点、片段分别去重。四格只含101和100，列和对照表60
missing-examples|正文|4.6|B|图|19|缺失边界与整窗屏蔽|P0、P4、P6|测试 C2/14|清单与帧号、figure_sources.19a/19b.references、V_1/M_1、figure19b.selected|boundary,rmfm-error,case19|C2 首轮首例，起帧1–13且两边界 V/M 横向可比。C14 同一剩余人工缺失点至多三组
repair-predictions|正文|4.6|F|图|20|误差下降与预测结果|P6|测试 C5/6＋原始|association、figure20_rule、records、scores_by_case、原帧映射|predictions,association,case20|优先 C5 同条件配齐，再 C6，再分找。受扰判错且误差严格下降。先带符号差中位片段再按有益点 G 选点
motion-tail|附录|3.2.4|A|图|14|归一化二阶差分尾部|P0|训练 31 视频|figure14.detail 的 x、exceed、rate，levels 阈值及表21(d) bins|training-tail,training-counts|中心帧2–17。严格大于阈值，右连续阶梯。六个分位点使用全精度阈值
weight-stability|附录|3.2.4|A|表|24|六档分位数下的权重稳定性|P0|训练 31 视频|levels.sources、table24、leave_one_out、table24_compact|training-tail,loo|每档31次重新估计，TVD 对比全训练。单关节最少点数和最少来源视频数分别取最小
remaining-points|附录|4.3.2|B|表|D13(a)|剩余缺失及涉及片段|P4|测试 C0/2/6/14|D13a.remaining、artificial_remaining、affected、ratio|remaining|点数轮内去重后累计，片段数和占比以当轮全片段为基准再平均
dependent-components|附录|4.3.2|B|表|D13(b)|特征依赖范围和实际变化|P4|测试 C0/2/6/14|D13b 的 defined、dependent、changed、ratio|remaining,rmfm-counts|按条件和八组统计。数量累计，比例轮均。V/M 末两帧固定零不入分母
detection-examples|附录|4.1.1|C|图|D1(e)|四类检测案例|P1|测试 D1(c)两条件及 D1(d)六条件|cases.json 的 rule_id、chosen.token、case、三态轨迹与三帧分数|pad-pairs,transitions,case-d1|四类首个合格批次。C0 只在第四类首批，保留不可判定原因与同值次序
threshold-policies|附录|4.1.3|C|表|D3|阈值策略比较|P2|测试 C0/3/4/5/6|table_D3、by_round、paired、differences|threshold-comparison|G 与 J 共用可判定掩码、分数及峰值。逐轮汇点，再轮均
endpoint-detection|附录|4.1.4|C|表|D4(b)|端点与非端点|P2|测试 C5/6 分别回查 C4|result.comparisons、members.jsonl、分组计数|endpoint-pairs|按复合条件分别分组。下降、跨阈、漏检分别核对有效配对、原超阈、原检出分母
interpolation-examples|附录|4.2.1|D|图|插值与回退|独立插值与回退位置|P3|测试 C5/6|figure_D5 的 case、original/raw/filled、frames、ref_frames、candidate|interpolation,case-d5|C5 端点和 C6 回退各按首次合格轮差值中位数取例。标参考帧与候选来源
candidate-density|附录|4.2.2|D|图|密度与实例|候选分数与收益|P3|测试 C5 优先|density.samples、cases、no_evidence、threshold，按 token 和位置联接输入、候选与参照|candidate-ranking,case-d6|三分数均有限的逐轮候选合并计点次，近似不变计入。阈值等号拒绝，缺类轮仍入密度
gate-sweep|附录|4.2.3 A2|D|图|D7|验证集接受阈值|P3|验证 C0/3/4/5|figure_D7.curve、frozen、separate、D7_1|validation-gates|五档线性横轴，1倍冻结线，0倍仍严格大于阈值，全部写回单列
no-evidence|附录|4.2.3 A1|D|表|D9|无结构证据的写回规则|P3|测试 C0/4/5/6|D9.valid、no_evidence、retain、full|missing-evidence|有证据规则固定。只改变无结构证据候选的决策，写回减保留
gate-thresholds|附录|4.2.3 A2|D|表|附表 D7-1|五档接受阈值与全部写回|P3|验证 C0/3/4/5|D7_1、figure_D7、有效轮明细|validation-gates|五档加全部写回。与验证曲线跨核同轮数值
equal-budget|附录|4.2.3 C|D|表|D10(c)|相同写回量的候选选择|P3|测试 C0/3/4/5/6/7|D10c 的 K、accepted、methods.modified、umr、nmeoff|selection|按条件轮次在全测试片段控制 K，累计写回另含无结构证据候选，实际修改单列
offset-endpoints|附录|4.3.1|E|表|D12|人工偏移端点|P4|测试 C7/5/6|D12 的 n、associated、detection_rate、modification_rate、input_nme、output_nme|fill,offset-endpoints|端点轮内去重，保留未检出和未改，保留关联但未填补的人工缺失
prediction-states|附录|4.4.3|F|表|按表 60 定义|八种预测状态|P6|测试 C1–7/13|table60 的 codes、counts、pf、nf 与三态预测|predictions,states|八条件×三轮，每行八态合计1337。PF=101+001，NF=110+010
"""


def catalog(additions=(), numbers=None):
    """扩展项有独立身份。重排、改印刷编号只改显示属性。"""
    rows = [dict(zip(FIELDS, line.split("|"), strict=True)) for line in _ROWS.splitlines()]
    for row in rows:
        row.update(protocol="AT-SR/1c2af01", design="原计划")
        row["dependencies"] = row["dependencies"].split(",")
    result = {}
    seen = set()
    for row in [*rows, *additions]:
        need(isinstance(row, dict), "图表登记必须为对象")
        need(not {"result", "status", "missing"} & row.keys(), "登记不可自报导出结果")
        for name in (*FIELDS, "design", "protocol"):
            if name != "dependencies":
                need(
                    isinstance(row.get(name), str) and row[name].strip(),
                    f"{row.get('id')} 缺少 {name}",
                )
        uid = row["id"]
        need(
            re.fullmatch("[a-z][a-z0-9-]*", uid) and uid != "all" and uid not in result,
            f"标识重复或无效 {uid}",
        )
        deps = row.get("dependencies")
        need(
            isinstance(deps, list)
            and deps
            and all(isinstance(d, str) and d.strip() for d in deps)
            and len(set(deps)) == len(deps),
            f"{uid} 缺少来源依赖或重复",
        )
        kind = row["kind"]
        need(
            kind in ("图", "表")
            and row["location"] in ("正文", "附录")
            and row["design"] in ("原计划", "派生展示", "事后探索"),
            f"登记类型错误 {uid}",
        )
        loc = "/".join(row[k] for k in ("location", "section", "kind", "work_number"))
        need(loc not in seen, f"重复定位 {loc}")
        seen.add(loc)
        label = ("tab:" if kind == "表" else "fig:") + uid
        result[uid] = dict(
            row, locator=loc, reference=label, output="TeX" if kind == "表" else "SVG/PDF"
        )
    for uid, number in (numbers or {}).items():
        need(uid in result and isinstance(number, str) and number.strip(), f"编号无效 {uid}")
        result[uid]["display_number"] = number
    return result


def select(entries, query):
    if query == "all":
        return list(entries.values())
    selected = [r for uid, r in entries.items() if query in (uid, r["locator"])]
    need(len(selected) == 1, f"请使用稳定标识或完整定位 {query}")
    return selected
