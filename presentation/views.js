const state = {
  page: "sum",
  year: 2024,
  cv: 4,
  region: "AU",
  window: "all",
  target: "drift",
  compare: "drift_matched",
  scope: "country",
  country: "England",
  fold: 0,
  group: "all",
  history: "hidden",
  period: 6,
  adjustment: "half",
  pair: 0,
  prior: "wide",
  policy: "chance",
  budget: 20,
  model: "roads",
};
const brand = () => T("Counts in context", "分层计数与预测");
const subtitle = () => T("Road collisions   /   Britain + Australia", "道路碰撞  /  英国与澳大利亚");
const tabs = () => [
  ["sum", T("The total", "总数")],
  ["replicate", T("Two countries", "两国复核")],
  ["transfer", T("New areas", "地区迁移")],
  ["scores", T("Local scores", "地区评分")],
  ["update", T("Traffic update", "车流更新")],
  ["priors", T("Priors", "先验敏感性")],
  ["review", T("Review lists", "记录复核")],
];
const footer = () =>
  T(
    "Each fatal collision counts once. GB data from DfT, Open Government Licence v3.0. Australian Road Deaths Database, BITRE, CC BY. Full attribution and dates in data/provenance.md. Historical model evaluation only.",
    "计数单位是致命碰撞事件，每起只计一次。英国数据由 DfT 按 OGL 3.0 授权，澳大利亚数据来自 BITRE 的 ARDD，采用 CC BY。完整来源和日期见 data/provenance.md。仅用于历史模型检验。",
  );
const green = "var(--accent)",
  gold = "var(--alt)",
  ink = "var(--dark)",
  slate = "#677b8e",
  red = "#a73d3c";
const unpack = (block) =>
  block.values.map((row) => Object.fromEntries(block.fields.map((k, i) => [k, row[i]])));
const rates = unpack(D.rates),
  records = unpack(D.records),
  points = unpack(D.overlap);
const years = [2020, 2021, 2022, 2023, 2024, 2025];
const avg = (rows, key) => mean(take(rows, key)),
  total = (rows, key) => sum(take(rows, key));
const yearPicker = () =>
  menu(
    "year",
    T("Target year", "目标年"),
    years.map((y) => [y, y]),
  );
const title = (id, en, zh) => "0" + id + "  /  " + T(en, zh);
const asInt = (x) => fmt(x, 0);
const yesNo = (n) =>
  '<span class="' +
  (n ? "inside" : "miss") +
  '">' +
  (n ? T("Inside", "覆盖") : T("Miss", "漏报")) +
  "</span>";
const bounds = (r) => asInt(r.lo) + " – " + asInt(r.hi);
const keyLabel = (k) =>
  ({
    independent: T("Independent", "各自波动"),
    shared: T("Shared", "共同波动"),
    baseline: T("Five-year product", "五年独立基线"),
    level: T("Last level", "保持水平"),
    drift: T("With drift", "加入趋势"),
    level_matched: T("Level · same mean", "水平 · 均值匹配"),
    drift_matched: T("Drift · same mean", "趋势 · 均值匹配"),
    country: T("Whole country", "留出整国"),
    known: T("Known areas", "有本地历史"),
    hidden: T("Hidden areas", "隐藏地区历史"),
    all: T("All areas", "全部地区"),
    small: T("Lower 50", "低里程 50 区"),
    large: T("Upper 50", "高里程 50 区"),
    middle: T("Middle 99", "中间 99 区"),
    England: T("England", "英格兰"),
    Scotland: T("Scotland", "苏格兰"),
    Wales: T("Wales", "威尔士"),
    roads: T("Roads + geography", "道路与地域"),
    intercept: T("Intercept", "纯截距"),
    inventory: T("Roads only", "仅道路"),
    direct: T("Direct · 5 years", "本地五年"),
    wide: T("Hierarchical", "分层模型"),
    fixed: T("Static filter", "静态滤波"),
    annual: T("Annual mixture", "年度混合"),
    pooled: T("Pooled", "完全合并"),
    recent: T("Roads · 5 years", "道路五年"),
    trend: T("Rate trend", "基准率趋势"),
    half_roads: T("50/50 + geography", "等权混合 · 含地域"),
    half_inventory: T("50/50 roads only", "等权混合 · 仅道路"),
    average_roads: T("Tuned + geography", "调权重 · 含地域"),
    shrunk_roads: T("Shrunk + geography", "收缩权重 · 含地域"),
    average_inventory: T("Tuned roads only", "调权重 · 仅道路"),
    shrunk_inventory: T("Shrunk roads only", "收缩权重 · 仅道路"),
    low: T("Lower centre", "较低中心"),
    high: T("Higher centre", "较高中心"),
    tight: T("Lower CV", "偏低变异"),
    loose: T("Higher CV", "偏高变异"),
    history: T("Earlier reports", "早年报告特征"),
    one: T("Hierarchical · 1 year", "分层一年"),
    year: T("Direct · 1 year", "本地一年"),
    slow: T("Slow dynamics", "慢变滤波"),
    fast: T("Fast dynamics", "快变滤波"),
    diffuse: T("Extra spread", "扩大方差"),
    chance: T("Chance of crossing", "达标概率"),
    excess: T("Expected excess", "期望超出量"),
    count: T("Expected count", "预期计数"),
    carry: T("No update", "维持原预测"),
    full: T("Full index ratio", "采用完整比值"),
    half: T("Square root", "采用比值平方根"),
    realised: T("Final mileage", "已知最终里程"),
  })[k] || E(k);
const pairs = (keys) => keys.map((s) => [s, keyLabel(s)]);
const metricNote = () =>
  cap(
    T(
      "RPS scores the entire distribution by adding squared errors in the cumulative probabilities. Lower is better. A 90% interval uses the 5th and 95th percentiles.",
      "RPS 把每条累计概率与实际结果的平方偏差相加，越低越好。90% 区间取第 5 和第 95 百分位。",
    ),
  );
const paper = (width, height, text, body) =>
  '<svg class="chart" role="img" aria-label="' +
  E(text) +
  '" viewBox="0 0 ' +
  width +
  " " +
  height +
  '">' +
  body +
  "</svg>";
const line = (x, y, b, c, color = "var(--line)", dash = "") =>
  '<line x1="' +
  x +
  '" x2="' +
  b +
  '" y1="' +
  y +
  '" y2="' +
  c +
  '" stroke="' +
  color +
  '" stroke-dasharray="' +
  dash +
  '"/>';
const label = (x, y, text, position = "middle", color = "var(--soft)", size = 12) =>
  '<text x="' +
  x +
  '" y="' +
  y +
  '" text-anchor="' +
  position +
  '" fill="' +
  color +
  '" font-size="' +
  size +
  '">' +
  E(text) +
  "</text>";
function histogram(a, b) {
  const w = innerWidth < 550 ? 340 : 628,
    h = w < 400 ? 253 : 289,
    l = 43,
    z = w - 11,
    t = 38,
    bottom = h - 36;
  const each = (k) => D.bins[state.year + "_" + state.cv + "_" + k];
  const local = each("independent"),
    shared = each("shared");
  const lo = Math.max(500, Math.floor((Math.min(a.observed, b.lo) - 80) / 100) * 100);
  const hi = Math.min(3000, Math.ceil((Math.max(a.observed, b.hi) + 80) / 100) * 100);
  const max = Math.ceil(10 * Math.max(...shared, ...local)) / 10;
  const X = (n) => l + ((z - l) * (n - lo)) / (hi - lo),
    Y = (n) => bottom - ((bottom - t) * n) / max;
  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = (max * i) / 4;
    g +=
      line(l, Y(v), z, Y(v)) + label(l - 7, Y(v) + 4, pct(v, Number.isInteger(100 * v) ? 0 : 1), "end");
  }
  const step = Math.ceil((hi - lo) / (w < 400 ? 4 : 7) / 100) * 100;
  for (let tick = lo; tick <= hi; tick += step) {
    if (X(tick) > w - 19) continue;
    g += label(X(tick), bottom + 22, asInt(tick));
  }
  for (const [values, color, alpha] of [
    [shared, green, 0.34],
    [local, gold, 0.4],
  ]) {
    let path = "";
    for (let i = 1; i <= 100; i++) {
      const x = 500 + (i - 1) * 25;
      if (x < lo || x >= hi) continue;
      const y = Y(values[i]);
      g +=
        '<rect x="' +
        X(x) +
        '" width="' +
        (X(x + 25) - X(x)) +
        '" y="' +
        y +
        '" height="' +
        Math.max(0, bottom - y) +
        '" fill="' +
        color +
        '" opacity="' +
        alpha +
        '"/>';
      path += (path ? "L" : "M") + X(x) + " " + y + "H" + X(x + 25);
    }
    g += '<path d="' + path + '" fill="none" stroke="' + color + '" stroke-width="1.85"/>';
  }
  const ix = X(a.observed);
  g += line(ix, t - 8, ix, bottom + 5, ink, "4 2");
  g += label(
    Math.min(w - 58, Math.max(70, ix)),
    18,
    T("Observed ", "实测 ") + asInt(a.observed),
    "middle",
    ink,
    13,
  );
  return (
    paper(w, h, T("Probability by groups of 25 fatal collisions", "每 25 起一组的预测概率"), g) +
    legend([
      { label: keyLabel("independent"), color: gold },
      { label: keyLabel("shared"), color: green },
    ])
  );
}
function totalView() {
  const rows = D.national.filter((r) => Math.round(r.cv * 100) === state.cv);
  downloadRows = rows;
  const a = rows.find((r) => r.year === state.year && r.law === "independent"),
    b = rows.find((r) => r.year === state.year && r.law === "shared");
  const x = rows.filter((r) => r.law === "independent"),
    y = rows.filter((r) => r.law === "shared");
  const display = (rows) =>
    rows.map((r) => [keyLabel(r.law), bounds(r), fmt(r.rps, 1), yesNo(r.covered)]);
  const text =
    state.cv === 0
      ? T("With no multiplier, the two joint forecasts coincide.", "波动设为零，两套联合预测完全重合。")
      : state.cv === 4
        ? T(
            "Development RPS selected 4%. Dropping any one of seven development years changes that choice. Six target years cannot establish long-run coverage.",
            "按开发期 RPS 选出 4%。七个开发年中去掉任一年都会改选。六个检验年不足以推断长期覆盖率。",
          )
        : state.cv === 8
          ? T(
              "The interval score selected 8% in development. Sharing still missed 2020 and 2022.",
              "按开发期区间分数选出 8%。共享变动仍漏掉了 2020 和 2022 年。",
            )
          : T(
              "Sensitivity check only. Counts inside the interval typically increase with its width.",
              "仅作敏感性检验。区间越宽，通常越容易覆盖真实值。",
            );
  return (
    intro(
      title(
        1,
        "Great Britain   ·   199 areas   ·   2020–25",
        "英国大不列颠  ·  199 个地区  ·  2020–25",
      ),
      T("Same local forecasts. Different totals?", "每个地区的预测都一样，总数呢？"),
      T(
        "Give every area the same forecast under both models. Then draw one multiplier per area or use a single draw for all 199. The mean stays fixed. The uncertainty around the sum can change.",
        "两个模型给每个地区完全相同的预测分布。一个让各区分别波动，另一个让 199 个地区共同波动。总数的均值相同，不确定性却会改变。",
      ),
    ) +
    tools(
      yearPicker(),
      options(
        "cv",
        T("Annual variation", "年度波动幅度"),
        [0, 4, 8, 12, 16].map((v) => [v, v + "%"]),
      ),
      exportLink(),
    ) +
    layout(
      panel(
        heading(
          T("Total fatal collisions", "致命碰撞总数"),
          '<span class="yearBadge">' + state.year + "</span>",
        ) +
          cap(
            T(
              "Probability per 25 collisions · central range shown",
              "每 25 起一组的概率 · 展示中心范围",
            ),
          ) +
          histogram(a, b) +
          table(
            [T("Multiplier", "波动"), T("90% interval", "90% 区间"), "RPS", T("Result", "结果")],
            display([a, b]),
            1,
          ),
      ),
      panel(
        heading(T("One year in detail", "单年细看")) +
          stats(
            stat(T("Predicted mean", "预测均值"), fmt(a.mean, 1), T("Both models", "两种模型")),
            stat(
              T("Recorded", "实际记录"),
              asInt(a.observed),
              T("Assigned areas", "归属明确的地区"),
              "accent",
            ),
          ) +
          heading(T("Six-year check", "六年检验")) +
          cap(T("Years inside the 90% interval", "实际落在 90% 区间的年份数")) +
          mini(keyLabel("independent"), total(x, "covered") / 6, total(x, "covered") + " / 6", gold) +
          mini(keyLabel("shared"), total(y, "covered") / 6, total(y, "covered") + " / 6", green) +
          table(
            [T("Model", "模型"), T("Avg. width", "平均宽度"), T("Avg. RPS", "平均 RPS")],
            [x, y].map((v) => [keyLabel(v[0].law), fmt(avg(v, "width"), 1), fmt(avg(v, "rps"), 2)]),
            1,
          ) +
          note(text),
      ),
    ) +
    panel(
      heading(T("Which years changed the answer?", "哪些年份影响了结论？")) +
        table(
          [
            T("Year", "年份"),
            T("Actual", "实际"),
            T("Independent interval", "独立区间"),
            T("Shared interval", "共同区间"),
            T("RPS change", "RPS 变化"),
          ],
          years.map((yr, i) => [
            yr,
            asInt(x[i].observed),
            bounds(x[i]),
            bounds(y[i]),
            signed(y[i].rps - x[i].rps),
          ]),
          years.indexOf(state.year),
        ) +
        metricNote() +
        cap(
          T(
            "Counts refer to police-reported fatal collisions across assigned areas. A collision with several deaths counts once. All forecasts use completed data through two years before the target, with revised DfT series.",
            "按英国警方记录的致命碰撞次数计数，涉及多人死亡也只计一次。仅统计归属明确的地区。使用修订后的 DfT 数据，历史截到目标年前两年。",
          ),
        ),
    )
  );
}

function replicate() {
  const selected = D.external.filter(
    (r) =>
      r.panel === state.region &&
      (state.window === "all" || (state.window === "first" ? r.year < 2020 : r.year >= 2020)),
  );
  const rows = (k) => selected.filter((r) => r.method === k),
    x = rows(state.target),
    y = rows(state.compare);
  const gap = x.map((r, i) => r.rps - y[i].rps);
  const same = state.compare === state.target + "_matched";
  const colour = mean(gap) < 0 ? "accent" : "";
  downloadRows = selected;
  const keys = ["baseline", "drift", "drift_matched", "level", "level_matched"];
  const titleRow = (k) => T("Average RPS", "平均 RPS") + " · " + keyLabel(k);
  const axis = x.map((r, i) => (innerWidth < 550 && i % 2 ? null : String(r.year).slice(2)));
  const shown = Math.ceil((1.05 * Math.max(...take(x, "rps"), ...take(y, "rps"))) / 40) * 40;
  const au = state.region !== "GB";
  const place = au ? T("Eight states and territories", "八个州和领地") : T("199 areas", "199 个地区");
  return (
    intro(
      title(2, "Counts alone  ·  external check", "只用历史次数  ·  外部复核"),
      T("Does the idea travel?", "换个国家，结论还成立吗？"),
      T(
        "Forecast the national total, then divide it into integer counts. Keep the allocation rule fixed and compare with a product of independent forecasts. Britain and Australia are fitted separately.",
        "先预测全国总数，再分配成各地的整数计数。固定分配规则，与各区独立的预测比较。英国和澳大利亚分别拟合。",
      ),
    ) +
    tools(
      menu("region", T("Data", "数据"), [
        ["AU", T("Australia", "澳大利亚")],
        ["GB", T("Great Britain", "大不列颠")],
        ["AU_2023_release", T("Australia · 2023 release", "澳大利亚 · 2023 版")],
      ]),
      options("window", T("Years", "年份"), [
        ["all", T("All", "全部")],
        ["first", "2014–19"],
        ["last", state.region === "AU_2023_release" ? "2020–22" : "2020–25"],
      ]),
      menu("target", T("Total model", "总数预测"), pairs(["drift", "level"])),
      menu("compare", T("Reference", "对照"), pairs(["baseline", "drift_matched", "level_matched"])),
      exportLink(),
    ) +
    layout(
      panel(
        heading(
          T("Yearly distribution score", "各年度分布评分"),
          '<span class="yearBadge">' + x[0].year + "–" + x.at(-1).year + "</span>",
        ) +
          stats(
            stat(titleRow(state.target), fmt(avg(x, "rps"))),
            stat(titleRow(state.compare), fmt(avg(y, "rps"))),
            stat(
              T("Difference", "差值"),
              signed(mean(gap)),
              T("Negative favours total model", "负数表示总数模型更好"),
              colour,
            ),
          ) +
          trend(
            T("Yearly RPS", "各年 RPS"),
            axis,
            [
              { label: keyLabel(state.target), values: take(x, "rps"), color: green },
              { label: keyLabel(state.compare), values: take(y, "rps"), color: gold },
            ],
            0,
            shown,
            asInt,
          ) +
          metricNote(),
      ),
      panel(
        heading(T("What is held fixed?", "固定了什么？")) +
          stats(
            stat(
              T("Annual wins", "胜出年数"),
              gap.filter((v) => v < 0).length + " / " + x.length,
              place,
              "accent",
            ),
            stat(
              T("90% hits", "90% 区间命中"),
              total(x, "covered") + " / " + x.length,
              T("Total model", "总数模型"),
            ),
          ) +
          note(
            same
              ? T(
                  "Every area has the same mean across these two methods. Variance, tails and dependence can all change. This check cannot isolate dependence alone.",
                  "这两个方法对各区的均值完全相同。方差、尾部和依赖关系均可改变，不能把改善单独归因于相关性。",
                )
              : T(
                  "Area means can differ here. To keep them equal, match the comparison label to the total forecast. The five-year product adds half an event per area before dividing by five.",
                  "这里的地区均值可以不同。若想保持一致，请选与总数模型同名的匹配组。五年基线先给各区加半起，再除以五。",
                ),
          ) +
          cap(
            T(
              "The preselected drift model lost on average to the five-year product in both 12-year panels. Against its own mean-matched reference, it won 9 of 12 years in each.",
              "预先指定的趋势模型在两国十二年平均分都输给五年基线。换成均值匹配对照，两国都赢了十二年中的九年。",
            ),
          ) +
          cap(
            T(
              "The older Australian release covers nine target years. Five of the 152 overlapping state-year counts changed in the later release.",
              "澳洲旧版覆盖九个检验年。新版修订了 152 个重叠州年中的 5 个。",
            ),
          ),
      ),
    ) +
    panel(
      heading(T("All five specifications", "全部五种设定")) +
        table(
          [
            T("Method", "方法"),
            "RPS",
            T("Hits", "命中"),
            T("Width", "宽度"),
            T("Interval score", "区间分数"),
            T("Local log loss", "地区对数损失"),
          ],
          keys.map((k) => {
            const r = rows(k);
            return [
              keyLabel(k),
              fmt(avg(r, "rps")),
              total(r, "covered") + " / " + r.length,
              fmt(avg(r, "width"), 1),
              fmt(avg(r, "interval_score"), 1),
              fmt(avg(r, "nll"), 4),
            ];
          }),
          [keys.indexOf(state.target), keys.indexOf(state.compare)],
        ) +
        cap(
          T(
            "Each method assigns the same probabilities to area allocations conditional on a given total. These counts-only comparisons use no road information. Lower loss is better. Coverage should be read alongside width.",
            "给定总数，五种方法对各地分配的概率完全相同。这组复核不使用道路信息。损失越小越好，覆盖率要和区间宽度一起看。",
          ),
        ),
    )
  );
}
function vertices(rows) {
  const sorted = [...rows].sort((a, b) => a.x - b.x || a.y - b.y);
  const side = (pts) => {
    const h = [];
    for (const p of pts) {
      while (h.length > 1) {
        const a = h.at(-2),
          b = h.at(-1);
        if ((b.x - a.x) * (p.y - a.y) > (b.y - a.y) * (p.x - a.x)) break;
        h.pop();
      }
      h.push(p);
    }
    return h.slice(0, -1);
  };
  return [...side(sorted), ...side(sorted.reverse())];
}
function hullPlot(train, hold) {
  const all = [...train, ...hold],
    w = innerWidth < 550 ? 340 : 620,
    h = 300;
  const x = take(all, "x"),
    y = take(all, "y"),
    lo = Math.floor(Math.min(...x)),
    hi = Math.ceil(Math.max(...x)),
    low = Math.floor(Math.min(...y)),
    top = Math.ceil(Math.max(...y));
  const X = (v) => 43 + ((w - 67) * (v - lo)) / (hi - lo),
    Y = (v) => h - 48 - ((h - 80) * (v - low)) / (top - low);
  let g = label(40, 14, T("Log road length in miles", "道路长度的自然对数 · 英里"), "start");
  for (let i = 0; i <= 4; i++) {
    const k = lo + ((hi - lo) * i) / 4,
      a = low + ((top - low) * i) / 4;
    g +=
      line(X(k), Y(low), X(k), Y(top)) +
      label(X(k), h - 26, fmt(k, 1)) +
      line(X(lo), Y(a), X(hi), Y(a)) +
      label(32, Y(a) + 4, fmt(a, 1), "end");
  }
  g +=
    '<polygon points="' +
    vertices(train)
      .map((p) => X(p.x) + "," + Y(p.y))
      .join(" ") +
    '" fill="var(--tint)" stroke="' +
    green +
    '" stroke-width="1.5" stroke-dasharray="5 4"/>';
  for (const r of all) {
    const sel = hold.includes(r);
    const color = sel ? (r.outside ? gold : green) : slate,
      rad = sel ? 4 : 2.3;
    g +=
      "<circle " +
      (sel ? 'data-place="' + E(r.area) + '" ' : "") +
      'cx="' +
      X(r.x) +
      '" cy="' +
      Y(r.y) +
      '" r="' +
      rad +
      '" fill="' +
      color +
      '" opacity="' +
      (sel ? 0.87 : 0.62) +
      '" stroke="white" stroke-width=".55"><title>' +
      E(D.areas[r.area]) +
      " · " +
      fmt(r.x, 2) +
      " / " +
      fmt(r.y, 2) +
      "</title></circle>";
  }
  return (
    paper(
      w,
      h,
      T("Training feature hull and held-out points", "训练集特征凸包与留出点"),
      g + label(w / 2, h - 3, T("Log traffic per road mile", "每英里道路车流强度的自然对数")),
    ) +
    legend([
      { color: slate, label: T("Training", "训练区") },
      { color: green, label: T("Held · inside", "留出 · 范围内") },
      { color: gold, label: T("Held · outside", "留出 · 范围外") },
    ])
  );
}
function transfer() {
  const byCountry = state.scope === "country";
  const rows = points.filter((r) => r.case === state.scope && r.year === state.year);
  const folded = byCountry ? state.country : state.fold;
  const slice = rows.filter((r) => r.fold === folded),
    train = rows.filter((r) => r.fold !== folded);
  const outside = slice.filter((r) => r.outside);
  const h = D.transfer.filter((r) => r.group === "all").sort((a, b) => a.nll - b.nll);
  const differences = avg(slice, "roads_minus_intercept");
  downloadRows = slice.map((s) => ({ ...s, name: D.areas[s.area] }));
  return (
    intro(
      title(3, "Geographic transfer  ·  exploratory", "跨地区迁移  ·  探索性分析"),
      T("How far outside the training data?", "新地区离训练数据有多远？"),
      T(
        "Hide every historical collision count for a set of areas. A dot outside the boundary has a combination of road length and traffic intensity beyond the training sample. Each dot is one area.",
        "对一组地区，隐藏它们过去所有的碰撞记录。边界外的点表示道路长度与车流强度的组合超出了训练样本范围。每个点是一个地区。",
      ),
    ) +
    tools(
      yearPicker(),
      options("scope", T("Holdout", "留出方式"), pairs(["country", "hidden"])),
      byCountry
        ? menu("country", T("Withhold", "隐藏"), pairs(["England", "Scotland", "Wales"]))
        : menu(
            "fold",
            T("Holdout group", "留出分组"),
            [0, 1, 2, 3, 4].map((k) => [k, k + 1]),
          ),
      exportLink(),
    ) +
    layout(
      panel(
        heading(
          T("Road features at the cutoff", "截止时的道路特征"),
          '<span class="yearBadge">' + (state.year - 2) + "</span>",
        ) +
          hullPlot(train, slice) +
          '<div class="detail"><label><span>' +
          T("Inspect a held area", "查看一个留出地区") +
          '</span><select id="heldName">' +
          [...slice]
            .sort((a, b) => D.areas[a.area].localeCompare(D.areas[b.area]))
            .map((r) => '<option value="' + E(r.area) + '">' + E(D.areas[r.area]) + "</option>")
            .join("") +
          '</select></label><div id="peek" aria-live="polite"></div></div>' +
          cap(
            T(
              "Intensity uses million motor vehicle miles per road mile. The outline is the convex hull in log coordinates, before any standardisation. Choose a coloured point or use the menu.",
              "强度以每英里道路的百万机动车英里衡量。轮廓是标准化前的对数特征凸包。可选择彩色点或下拉菜单查看地区。",
            ),
          ),
      ),
      panel(
        heading(T("Selected holdout", "当前留出组")) +
          stats(
            stat(
              T("Outside", "凸包外"),
              outside.length + " / " + slice.length,
              T("Held areas", "留出地区"),
              "accent",
            ),
            stat(
              T("Log loss change", "对数损失变化"),
              signed(differences, 3),
              T("Roads minus intercept", "道路模型减截距模型"),
            ),
          ) +
          table(
            [T("Subset", "子集"), T("Areas", "地区数"), T("Change", "差值")],
            [slice.filter((r) => !r.outside), outside].map((q, i) => [
              i ? T("Outside", "范围外") : T("Inside", "范围内"),
              q.length,
              q.length ? signed(avg(q, "roads_minus_intercept"), 3) : "—",
            ]),
          ) +
          note(
            T(
              "A negative difference favours road features. In six whole-country tests, 167 of 198 London observations fell outside the boundary, versus 19 with five groups. Elsewhere, extrapolation did not always hurt.",
              "负差值表示道路信息有帮助。六年整国留出中，伦敦 198 条记录有 167 条落在边界外，分成五组时只有 19 条。在其他地方，外推未必更差。",
            ),
          ) +
          cap(
            T(
              "Leaving out England also removes all examples of the London indicator. Two continuous features cannot reveal this problem.",
              "留出英格兰也会移除全部伦敦样本。两项连续特征的图无法显示这个问题。",
            ),
          ),
      ),
    ) +
    panel(
      heading(T("Can two imperfect models help each other?", "混合两个不完美的预测会怎样？")) +
        cap(
          T(
            "All country holdouts, 2020–25. Each area-year has equal weight. Combine probabilities with the intercept model. The tuning procedure uses only the other countries.",
            "汇总 2020–25 全部整国留出记录，各地区年等权。将特征模型与截距模型的概率混合，调权重时只使用另外两地的记录。",
          ),
        ) +
        table(
          [
            T("Method", "方法"),
            T("Log loss", "对数损失"),
            T("Change", "变化"),
            T("Years won", "胜出年份"),
            "RPS",
          ],
          h.map((r) => [
            keyLabel(r.method),
            fmt(r.nll, 4),
            signed(r.delta, 4),
            r.method === "intercept" ? "—" : r.winning_years + " / 6",
            fmt(r.rps, 3),
          ]),
          h.findIndex((r) => r.method === "half_roads"),
        ) +
        cap(
          T(
            "The equal mixture wins on mean log loss overall, but still loses to the intercept in London. The rule was investigated after the original comparison.",
            "等权混合的整体对数损失最低，在伦敦仍输给截距模型。这项检查是在看到原结果后增加的。",
          ),
        ),
    )
  );
}

function scores() {
  const rows = D.scores
    .filter((r) => r.case === state.history && r.group === state.group)
    .sort((a, b) => a.nll - b.nll);
  downloadRows = rows;
  const road = rows.find((r) => r.method === "roads"),
    ref = rows.find((r) => r.method === "intercept");
  const pivot = D.contrasts.find(
    (r) => r.case === state.history && r.first === "roads" && r.reference === "intercept",
  );
  const pit = D.pit[state.history + "_roads"];
  const rows2 = D.coherence;
  const coherent = ["independent4", "shared4", "shared8", "level_dirichlet", "drift_dirichlet"];
  const names = [
    T("Independent 4%", "独立 4%"),
    T("Shared 4%", "共同 4%"),
    T("Shared 8%", "共同 8%"),
    T("Level + shares", "保留水平后分配"),
    T("Drift + shares", "引入趋势后分配"),
  ];
  return (
    intro(
      title(4, "British area forecasts  ·  2020–25", "英国地区预测  ·  2020–25"),
      T("What does local history buy?", "本地历史信息值多少？"),
      T(
        "Compare the probability assigned to each recorded count. A single year, a five-year window and a full history offer different amounts of evidence. Lower loss is better.",
        "比较模型赋予实际次数的概率。单年、最近五年和完整历史提供不同分量的证据。损失越低越好。",
      ),
    ) +
    tools(
      options("history", T("Available records", "历史条件"), pairs(["known", "hidden", "country"])),
      menu(
        "group",
        T("Exposure or geography", "里程或地区"),
        pairs(["all", "small", "middle", "large", "England", "Scotland", "Wales"]),
      ),
      exportLink(),
    ) +
    layout(
      panel(
        heading(
          T("Local outcomes", "地区结果"),
          '<span class="yearBadge">' + asInt(road.n) + T(" records", " 条") + "</span>",
        ) +
          table(
            [T("Model", "模型"), T("Log loss", "对数损失"), "RPS", "MAE", T("Coverage", "覆盖率")],
            rows.map((r) => [
              keyLabel(r.method),
              fmt(r.nll, 4),
              fmt(r.rps, 3),
              fmt(r.mae, 2),
              pct(r.coverage, 1),
            ]),
            rows.findIndex((r) => r.method === "roads"),
          ) +
          cap(
            T(
              "Local RPS groups 129 and higher into a final bin. MAE is mean absolute error of predicted counts. Coverage uses discrete central 90% intervals.",
              "地区 RPS 把 129 起及以上合在最后一格。MAE 是预测均值的平均绝对误差。覆盖率使用离散的中央 90% 区间。",
            ),
          ),
      ),
      panel(
        heading(T("Adding roads and geography", "增加道路和地域特征")) +
          stats(
            stat(
              T("Log loss change", "对数损失变化"),
              signed(road.nll - ref.nll, 4),
              T("vs. intercept", "相对纯截距"),
              road.nll < ref.nll ? "accent" : "",
            ),
            stat(
              T("Coverage", "实际覆盖率"),
              pct(road.coverage, 1),
              T("Model mass ", "模型区间内概率 ") + pct(road.expected_coverage, 1),
            ),
          ) +
          note(
            T("Across all areas, the log-loss change was ", "全部地区的损失差为 ") +
              signed(pivot.loss, 4) +
              T(
                ". Resampling entire area histories gave a 95% range of ",
                "。按整段地区历史重抽样，95% 范围为 ",
              ) +
              signed(pivot.area_low, 4) +
              " / " +
              signed(pivot.area_high, 4) +
              T(". This holds the six years fixed.", "。这一范围以六个固定年份为条件。"),
          ) +
          divider +
          heading(T("Calibration · all areas", "概率校准 · 全部地区")) +
          pit
            .map((v, i) =>
              mini(10 * i + "–" + (10 * i + 10) + "%", v / 0.2, pct(v, 1), i % 2 ? green : slate),
            )
            .join("") +
          cap(
            T(
              "Integrated randomised PIT for the road model. Each bar would average 10% under perfect calibration. A full track represents 20%.",
              "道路模型的离散概率积分变换，对随机化解析取平均。理想校准时每组约为 10%，满格表示 20%。",
            ),
          ),
      ),
    ) +
    panel(
      heading(T("Exploratory check · forecast the sum first", "追加检验 · 先预测总数")) +
        cap(
          T(
            "Known areas only, all six years. A random vector of area shares divides up the forecast total. This approach can improve RPS while requiring much wider intervals.",
            "使用全部已知地区和六个目标年。先预测总数，再通过一组随机份额分配给各地区。这样可以改善 RPS，但往往需要更宽的区间。",
          ),
        ) +
        table(
          [
            T("Joint forecast", "联合预测"),
            T("Local loss", "地区损失"),
            T("Total RPS", "总数 RPS"),
            T("Total width", "总数区间宽度"),
            T("Covered years", "覆盖年数"),
            T("Vector log loss", "联合对数损失"),
          ],
          coherent.map((m, i) => {
            const r = rows2.filter((a) => a.method === m);
            return [
              names[i],
              fmt(avg(r, "nll"), 4),
              fmt(avg(r, "total_rps")),
              fmt(avg(r, "total_width"), 1),
              total(r, "total_hit") + " / 6",
              fmt(avg(r, "joint_loss"), 2),
            ];
          }),
          4,
        ) +
        metricNote(),
    )
  );
}
function updates() {
  const rows = D.nowcast.filter((r) => r.cv === 0.04 && [0, 12, state.period].includes(r.month));
  const get = (k) => rows.filter((r) => r.update === k);
  const moved = get(state.adjustment),
    base = get("carry"),
    real = get("realised");
  downloadRows = rows;
  const byYear = moved.map((a, i) => a.rps - base[i].rps);
  const list = [base, moved, real];
  const series = list.map((xs, i) => ({
    label: keyLabel(xs[0].update),
    values: take(xs, "rps"),
    color: [gold, green, slate][i],
    dash: i === 2,
  }));
  return (
    intro(
      title(5, "Exploratory update  ·  daily public traffic index", "探索性更新  ·  公开日度车流指数"),
      T("Better traffic data, better forecasts?", "里程估得更准，预测就更好吗？"),
      T(
        "Update the carried mileage with a national index through a chosen month. Take the ratio to the same months two years earlier. Use the full change or half the change in log terms.",
        "用指定月份之前的全国车流指数调整里程。将本年截至当月的日均指数除以两年前同期值。尝试完整比值或比值的平方根。",
      ),
    ) +
    tools(
      options("period", T("Index through", "指数截至"), [
        [3, T("March", "3 月")],
        [6, T("June", "6 月")],
        [9, T("September", "9 月")],
      ]),
      options("adjustment", T("Multiplier", "调整方式"), pairs(["full", "half"])),
      exportLink(),
    ) +
    layout(
      panel(
        heading(T("Total score by target year", "总数分布逐年得分")) +
          stats(
            stat(T("Unchanged RPS", "原始 RPS"), fmt(avg(base, "rps"))),
            stat(T("Updated RPS", "更新后 RPS"), fmt(avg(moved, "rps")), "", "accent"),
            stat(T("Years improved", "改善年份"), byYear.filter((v) => v < 0).length + " / 6"),
          ) +
          trend(
            "RPS",
            years.map((v) => String(v).slice(2)),
            series,
            0,
            Math.ceil(Math.max(...series.flatMap((s) => s.values)) / 80) * 80,
            asInt,
          ) +
          metricNote(),
      ),
      panel(
        heading(T("Watch the later years", "留意后三年")) +
          table(
            [T("RPS change", "RPS 变化"), "2020–22", "2023–25"],
            [["Δ", signed(mean(byYear.slice(0, 3))), signed(mean(byYear.slice(3)))]],
          ) +
          note(
            T(
              "At the June cutoff, taking a square root improves all first three years, then loses every one of the next three. Even final traffic cannot fix a misspecified collision rate.",
              "用半年指数的平方根修正，前三年全部改善，后三年全都变差。即使给出最终里程，也无法修正错误的碰撞率假设。",
            ),
          ) +
          cap(
            T(
              "The index begins on 1 March 2020. Earlier dates are assigned the reference level of one. Only the last three comparisons need no padding. Inputs are revised and become available after the index month.",
              "指数始于 2020 年 3 月 1 日，此前日期按基准 1 填充。只有最后三次对照完全不需填充。指数会修订，且要在当月过后才发布。",
            ),
          ) +
          cap(
            T(
              "All totals use the same 4% shared annual shock. Final mileage is a retrospective scenario.",
              "所有总数采用相同的 4% 共同波动。最终真实里程只用于事后对照。",
            ),
          ),
      ),
    ) +
    panel(
      heading(T("What changed the count error?", "计数误差从哪里来？")) +
        table(
          [
            T("Year", "年份"),
            T("Multiplier", "倍数"),
            T("Actual", "实际"),
            T("Forecast", "预测"),
            T("Mileage component", "里程部分"),
            T("Remaining error", "其余误差"),
            T("Change in RPS", "RPS 变化"),
          ],
          moved.map((r, i) => [
            r.year,
            fmt(r.projected_billion / base[i].projected_billion, 3),
            asInt(r.observed),
            fmt(r.mean, 1),
            signed(r.mean - real[i].mean, 1),
            signed(real[i].signed, 1),
            signed(byYear[i]),
          ]),
        ) +
        cap(
          T(
            "Mileage component equals the forecast minus the forecast using final area mileage. The remaining error is the latter minus the observed count. Together they give signed error. This identity has no causal interpretation.",
            "里程部分等于当前预测减去采用各地区最终里程的预测。后者减去实际值为其余误差。两项之和是预测减实际的有符号误差。这是算术分解，不代表因果关系。",
          ),
        ),
    )
  );
}

function priors() {
  const pair = D.reversals[state.pair];
  const name = (k) => E(D.areas[k]);
  const xs = [pair.first, pair.second].map((k) =>
    rates.find((r) => r.prior === state.prior && r.area === k),
  );
  const choices = ["wide", "tight", "loose", "low", "high"];
  const at = (k) => D.peers.filter((r) => r.prior === k);
  const pairNames = (r) => name(r.first) + " / " + name(r.second);
  const compareLabel =
    state.prior === "wide" ? T("Reference prior", "参考先验") : T("Alternative prior", "其他先验");
  downloadRows = D.reversals.map((r) => ({
    ...r,
    area_a: D.areas[r.first],
    area_b: D.areas[r.second],
  }));
  return (
    intro(
      title(6, "Historical rate estimates  ·  2015–19", "历史发生率估计  ·  2015–19"),
      T("Which rate is higher?", "哪一个发生率更高？"),
      T(
        "Ordering posterior means and asking which latent rate is more likely to be higher disagree in 136 of 19,701 pairs. All disagreements are close calls. Excluding the smallest exposure leaves 132.",
        "按后验均值排序和比较真实发生率谁更可能较高，19,701 对中有 136 对答案相反。它们都很接近五五开。去掉里程最小的地区仍有 132 对。",
      ),
    ) +
    tools(
      menu(
        "pair",
        T("Pair under the reference prior", "参考先验下的反向案例"),
        D.reversals.map((v, i) => [i, i + 1 + " · " + pairNames(v)]),
      ),
      exportLink(),
    ) +
    layout(
      panel(
        heading(T("A small difference in means", "均值只差一点点")) +
          cap(
            T(
              "Rates per billion motor vehicle miles under the reference prior.",
              "参考先验下每十亿机动车英里的发生率。",
            ),
          ) +
          stats(
            stat(
              "A · " + name(pair.first),
              fmt(pair.first_mean, 4),
              T("Higher mean", "均值较高"),
              "accent",
            ),
            stat("B · " + name(pair.second), fmt(pair.second_mean, 4), T("Lower mean", "均值较低")),
          ) +
          heading(T("Chance of the higher latent rate", "潜在发生率较高的后验概率")) +
          mini("A", pair.probability, pct(pair.probability, 2), green) +
          mini("B", 1 - pair.probability, pct(1 - pair.probability, 2), gold) +
          note(
            T(
              "B has the edge on probability. Even the strongest reversal is only 3.15 percentage points from a coin flip. This is a comparison of estimators and loss functions, never a regional safety ranking.",
              "B 的胜出概率略高。最明显的一对距五五开也只有约 3.15 个百分点。这里只对比估计量和决策准则，不能用作地区安全排名。",
            ),
          ),
      ),
      panel(
        heading(T("Change the prior", "改变先验")) +
          tools(
            menu(
              "prior",
              T("Assumption", "假设"),
              choices.map((k) => [k, k === "wide" ? T("Reference", "参考") : keyLabel(k)]),
            ),
          ) +
          table(
            [compareLabel, "A", "B"],
            [
              [T("Collisions", "致命碰撞数"), ...xs.map((r) => r.events)],
              [T("Billion miles", "十亿英里"), ...xs.map((r) => fmt(r.billion_miles, 4))],
              [T("Raw rate", "原始发生率"), ...xs.map((r) => fmt(r.raw, 3))],
              [T("Posterior mean", "后验均值"), ...xs.map((r) => fmt(r.mean, 4))],
              [T("Posterior SD", "后验标准差"), ...xs.map((r) => fmt(r.sd, 3))],
              [T("Pooling weight", "总体权重"), ...xs.map((r) => pct(r.pool_weight, 1))],
            ],
            3,
          ) +
          cap(
            T(
              "Changing this assumption updates the table only. The probability comparison stays on the reference prior. The pooling weight is the average conditional weight on the population mean.",
              "切换先验只更新本表。上方的两两概率比较始终使用参考先验。总体权重是条件收缩权重的后验平均值。",
            ),
          ),
      ),
    ) +
    panel(
      heading(T("How many peer histories remain?", "可借鉴的历史还剩多少？")) +
        cap(
          T(
            "Average hidden-area log loss, 2020–25. Each column changes how many real peer histories the model can use.",
            "2020–25 隐藏地区的平均对数损失。每列改变用于拟合的真实同组地区数量。",
          ),
        ) +
        table(
          [T("Prior", "先验"), "8", "32", T("All · 159 or 160", "全部 · 159 或 160")],
          choices.map((k) => [
            k === "wide" ? T("Reference", "参考") : keyLabel(k),
            ...at(k).map((v) => fmt(v.nll, 4)),
          ]),
          choices.indexOf(state.prior),
        ) +
        cap(
          T(
            "Five nested subset draws at 8 and 32 per fold. These reuse outcomes. The prior centre or expected spread of area rates changes between rows.",
            "每折对 8 和 32 个地区分别做五次嵌套抽取，重复使用相同的目标记录。每行改变总体发生率中心或地区间的相对离散程度。",
          ),
        ),
    )
  );
}
function review() {
  const model = state.model,
    size = state.budget;
  const rows = D.review.filter((r) => r.method === model && r.slots === size);
  const active = rows.filter((r) => r.policy === state.policy),
    now = active.find((r) => r.year === state.year);
  const plan = records
    .filter((r) => r.method === model && r.year === state.year)
    .sort((a, b) => a[state.policy + "_rank"] - b[state.policy + "_rank"])
    .slice(0, size);
  const policies = ["chance", "excess", "count"];
  downloadRows = plan.map((r) => ({ ...r, name: D.areas[r.area], rule: state.policy, slots: size }));
  return (
    intro(
      title(7, "Retrospective selection  ·  records only", "历史名单复核  ·  仅作记录检验"),
      T("Which records would you check?", "如果只能复核一部分记录呢？"),
      T(
        "A record qualifies when its count reaches 1.5 times its past five-year average, rounded up, with a minimum of three. Pick a list before looking at outcomes. One slot buys one record review.",
        "历史五年均值的 1.5 倍向上取整，最低为三起。达到门槛就记为命中。先按预测选名单，再对照结果。一个名额只能复核一条记录。",
      ),
    ) +
    tools(
      yearPicker(),
      menu("model", T("Forecast", "模型"), pairs(["roads", "fixed", "wide", "direct"])),
      options(
        "budget",
        T("Annual slots", "每年名额"),
        [5, 10, 20, 40].map((k) => [k, k]),
      ),
      menu("policy", T("Sort by", "排序依据"), pairs(policies)),
      exportLink(),
    ) +
    layout(
      panel(
        heading(T("Keep the same rule for six years", "六年始终使用同一规则")) +
          stats(
            stat(
              T("Actual hits", "实际命中"),
              total(active, "hits") + " / " + size * 6,
              T("Selected records", "选中记录"),
              "accent",
            ),
            stat(T("Predicted hits", "预测命中"), fmt(total(active, "expected_hits"), 1)),
            stat(
              T("Random selection", "随机选取"),
              fmt(total(active, "random_hits"), 1),
              T("In expectation", "期望值"),
            ),
          ) +
          table(
            [
              T("Objective", "目标"),
              T("Hits", "命中"),
              T("Excess units", "超出量"),
              T("Swaps", "替换数"),
            ],
            policies.map((k) => {
              const q = rows.filter((r) => r.policy === k);
              return [keyLabel(k), total(q, "hits"), total(q, "extra"), total(q, "changes")];
            }),
            policies.indexOf(state.policy),
          ) +
          cap(
            T(
              "Excess counts from the threshold upward, including one unit for reaching it. Swaps are replacements relative to the chance-based selection.",
              "超出量从门槛本身开始计数，刚到门槛计一。替换数是相对概率排序名单替换的名额。",
            ),
          ),
      ),
      panel(
        heading(T("Selected year", "当前年份"), '<span class="yearBadge">' + state.year + "</span>") +
          stats(
            stat(
              T("Found", "命中"),
              now.hits + " / " + now.events,
              T("Of all qualifying records", "占全部达标记录"),
            ),
            stat(T("Hindsight ceiling", "事后上限"), now.best_hits, T("With this budget", "同样名额")),
          ) +
          note(
            T(
              "Expected counts tend to favour larger areas with higher thresholds. A threshold event rewards a different choice. Neither objective estimates harm prevented.",
              "按预期总数往往会选中门槛也较高的大地区。若目标是达到门槛，最优名单就会不同。两项都不能推断避免了多少伤害。",
            ),
          ),
      ),
    ) +
    panel(
      heading(T("Check the individual records", "复核各条记录")) +
        cap(
          T("Ranked with information through ", "历史截到 ") +
            (state.year - 2) +
            T(
              ". Shading marks observed hits. Export includes only the selected list.",
              " 年。着色为实际命中。导出仅包含当前名单。",
            ),
        ) +
        table(
          [
            "#",
            T("Area", "地区"),
            T("Threshold", "门槛"),
            T("Mean", "均值"),
            T("Chance", "概率"),
            T("Expected excess", "期望超出量"),
            T("Observed", "实际"),
          ],
          plan.map((r, i) => [
            i + 1,
            E(D.areas[r.area]),
            r.threshold,
            fmt(r.mean),
            pct(r.probability, 1),
            fmt(r.excess),
            r.observed,
          ]),
          plan.flatMap((r, i) => (r.observed >= r.threshold ? [i] : [])),
        ),
    )
  );
}
function adjust(key) {
  if (key === "target") state.compare = state.target + "_matched";
}
function enhance() {
  for (const wrap of document.querySelectorAll(".scroller")) {
    if (wrap.scrollWidth > wrap.clientWidth + 2) {
      wrap.insertAdjacentHTML(
        "beforebegin",
        '<div class="hint">' + T("Scroll table sideways", "横向滑动可查看更多列") + " →</div>",
      );
    }
  }
  const select = $("heldName");
  if (!select) return;
  const dots = [...document.querySelectorAll("circle[data-place]")];
  function choose(area) {
    select.value = area;
    const mark = dots.find((r) => r.dataset.place === area);
    const target = downloadRows.find((r) => r.area === area);
    document.querySelector("#marker")?.remove();
    const ring = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    for (const k of ["cx", "cy"]) ring.setAttribute(k, mark.getAttribute(k));
    ring.id = "marker";
    ring.setAttribute("r", "7");
    ring.setAttribute("fill", "none");
    ring.setAttribute("stroke", ink);
    ring.setAttribute("stroke-width", "2");
    ring.setAttribute("pointer-events", "none");
    mark.parentElement.appendChild(ring);
    $("peek").textContent =
      (target.outside ? T("Outside", "范围外") : T("Inside", "范围内")) +
      T(" · Δ log loss ", " · 对数损失变化 ") +
      signed(target.roads_minus_intercept, 3);
  }
  for (const el of dots) el.addEventListener("click", () => choose(el.dataset.place));
  select.addEventListener("change", () => choose(select.value));
  choose(select.value);
}
function page() {
  return { sum: totalView, replicate, transfer, scores, update: updates, priors, review }[state.page]();
}
