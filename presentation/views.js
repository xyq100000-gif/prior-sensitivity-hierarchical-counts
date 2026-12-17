const state={page:'exposure',prior:'historical',time:1,count:13,pop:'gamma',n:8,mu:4,mix:'mix50',cost:2,known:6};
const brand=()=>T('Prior sensitivity','先验敏感性');
const subtitle=()=>T('Bayesian counts  /  Group decisions','贝叶斯计数  /  组间决策');
const tabs=()=>[['exposure',T('Two groups','两组决策')],['ties',T('Ranking audit','排名复核')],['simulation',T('Simulation','模拟实验')],['cost',T('Alert costs','告警成本')],['evidence',T('Borrowing','信息借用')]];
const footer=()=>T('Synthetic counts only. Every historical prior is hypothetical. Probabilities are conditional on the model and data.','全部使用模拟计数。历史先验来自假设，所有概率都依赖模型与观测。');
const names=()=>({weak:T('Weak','弱先验'),historical:T('Historical','历史先验'),discounted:T('Discounted','折扣先验'),mix10:T('10% mixture','混合 10%'),mix50:T('50% mixture','混合 50%'),mix90:T('90% mixture','混合 90%'),pooled:T('Pooled','完全合并')});
const priors=['weak','historical','discounted','mix50'],ratios=[.5,1,1.5,2,3,5,10];
const priorField=()=>options('prior',T('Prior for the population rate','总体速率的先验'),priors.map(v=>[v,names()[v]]));
const priordesc=()=>({weak:T('Weak prior centred at 1.','弱先验的均值为 1。'),historical:T('Concentrated historical prior centred at 6.','集中的历史先验，均值为 6。'),discounted:T('Historical mean 6, with ten times the variance.','历史先验均值仍为 6，方差扩大 10 倍。'),mix50:T('Initially equal weights on the weak and historical components.','弱先验和历史先验的初始权重各占一半。')})[state.prior];
const choiceCard=(title,group,text)=>'<div class="choiceCard"><h3>'+title+'</h3><strong>'+T('Choose ','选 ')+group+'</strong><div class="small">'+text+'</div></div>';
function exposure(){
 const m=D.exposure.filter(r=>r.prior===state.prior);
 const row=m.find(r=>r.exposure_a===state.time);
 const now=D.exposure.filter(r=>r.exposure_a===state.time);
 const opposite=row.choice_mean!==row.choice_probability;
 const time=state.time,prob=row.p_a_gt_b;
 downloadRows=D.exposure;
 const series=[{label:T('Group A','A 组'),color:'var(--accent)',values:take(m,'mean_a')},{label:T('Group B','B 组'),color:'var(--alt)',values:take(m,'mean_b')}];
 return intro(T('01   /   Unequal exposure','01   /   观测时长不同'),T('Which group would you choose?','你会选哪一组？'),T('A records one event per period. B records 11 in ten. Keep both observed rates fixed and give A more history. The model refits both groups against the same background of 50 groups.','A 组每期观测到 1 次事件，B 组 10 期共 11 次。保持双方观测速率不变，只延长 A 的观测时间。每个情景都在相同的 50 组背景上重新拟合。'))+
 tools(priorField(),options('time',T('Periods for A','A 组观测期数'),m.map(r=>[r.exposure_a,r.exposure_a])))+
 layout(panel(heading(T('Estimated event rates','每期事件速率的后验均值'),exportLink())+stats(
 stat(T('Mean A','A 组均值'),fmt(row.mean_a,4),time===1?T('1 event / 1 period','1 次事件，1 期'):time+T(' events / ',' 次事件，')+time+T(' periods',' 期'),'accent'),
 stat(T('Mean B','B 组均值'),fmt(row.mean_b,4),T('11 events / 10 periods','11 次事件，10 期')),stat(T('A minus B','A 减 B'),signed(row.gap,4),T('Events per period','次 / 期')))+
 trend(T('Mean rates by A exposure','两组速率随 A 观测期数的变化'),m.map(r=>r.exposure_a),series,.95,1.25,v=>fmt(v,2),time-1,3)+
 cap(T('Horizontal axis shows periods observed for A. Each point is a new fit. The ten constructed scenarios share the same background.','横轴为 A 组观测期数。每个点都重新拟合，10 个构造情景使用同一背景。'))),
 panel(heading(T('Two ways to define success','两种目标，各自选谁？'))+
 choiceCard(T('Maximise the expected rate','最大化选中组的期望速率'),row.choice_mean,T('Expected advantage of ','期望优势为 ')+fmt(Math.abs(row.gap),4)+T(' events per period.',' 次 / 期。'))+
 choiceCard(T('Pick the truly higher rate','尽可能猜对哪一组的真实速率更高'),row.choice_probability,T('Probability of a correct pick ','选对的后验概率为 ')+pct(Math.max(prob,1-prob))+T('.','。'))+
 mini(T('P(A > B)','A 胜过 B'),prob,pct(prob))+
 note('<b>'+T(opposite?'Different choices. ':'Same choice. ',opposite?'两个目标给出不同选择。':'两个目标选择一致。')+'</b>'+T('A long right tail can lift the mean even when a group wins less than half the time.','即使一组的胜率不足一半，右侧长尾也可能抬高它的期望值。'))+cap(priordesc())))+
 panel(heading(T('Same observations, different priors','相同观测，不同先验'))+table([T('Prior','先验'),T('Mean A','A 均值'),T('Mean B','B 均值'),T('Gap','差值'),'P(A > B)',T('Mean choice','按期望选'),T('Win choice','按胜率选')],now.map(r=>[names()[r.prior],fmt(r.mean_a,4),fmt(r.mean_b,4),signed(r.gap,4),pct(r.p_a_gt_b),r.choice_mean,r.choice_probability]),now.findIndex(r=>r.prior===state.prior))+
 cap(T('Under the historical prior the mean favours A for one or two periods. The win probability favours B in all ten scenarios. With ten periods each, the two groups have equal exposure.','历史先验下，按期望选择 A 仅出现在前两种情景。按胜率始终选 B。当双方观测期数都为 10 时，时长相同。')));
}
function ties(){
 const a=D.balanced.find(r=>r.prior===state.prior),r=D.ranks.find(r=>r.count===state.count);
 const lo=D.loo.find(x=>x.prior===state.prior&&x.count===r.count);
 const nam=names(),idx=D.ranks.indexOf(r);
 const marks=Array.from({length:50},(_,i)=>'<span class="'+(i<9?'sure':i<12?'tied':'')+'"></span>').join('');
 const rank=x=>x.first_rank===x.last_rank?x.first_rank:x.first_rank+'–'+x.last_rank;
 downloadRows=D.ranks;
 return intro(T('02   /   Equal exposure','02   /   相同观测时长'),T('Three groups share the last place in the top ten','排名第十的名额，三个组并列'),T('All 50 groups were observed over ten periods. The posterior mean is an increasing straight line in each group’s count. A shared prior can change its slope and intercept while preserving every ordering.','50 组都观察了 10 期。各组后验均值是总计数的递增线性函数。共同先验会改变斜率和截距，但不会改变各组的先后与并列。'))+
 tools(priorField(),menu('count',T('Observed total','观测总数'),D.ranks.map(x=>[x.count,x.count+T(' events',' 次')])))+
 layout(panel(heading(T('Rank the expected rates','按期望速率排序'),exportLink())+
 '<div class="formula">'+T('Rate','速率')+' = '+fmt(a.intercept,4)+' + '+fmt(a.slope,4)+' × '+r.count+' = '+fmt(r[state.prior],4)+'</div>'+
 stats(stat(T('Positions','占据名次'),rank(r),r.groups.replaceAll('|',' · '),'accent'),stat(T('Top-ten share','进入前十的份额'),pct(r.top10_share,1),T('Uniform tie break','仅指均匀打破并列')),stat(T('Groups tied here','该计数的组数'),r.frequency,T('Count ','计数为 ')+r.count))+
 '<div class="groupBar" aria-hidden="true">'+marks+'</div>'+legend([{label:T('9 above','前 9 组'),color:'var(--accent)'},{label:T('3 at 13 events','3 组同为 13 次'),color:'var(--alt)'},{label:T('38 below','其余 38 组'),color:'#dfe4ed'}])+
 note(T('G11, G20 and G23 tie at 13 events. Pick one of them after taking the nine higher totals. Two valid lists can share either nine or ten names.','G11、G20、G23 均为 13 次。从更高的 9 组之后再选其中任意一组，两个合法名单可以重合 9 个或 10 个名字。'))),
 panel(heading(T('A separate uncertainty','真实排名仍有不确定性'))+
 stats(stat(T('P(14 beats 13)','14 次组真实速率较高的概率'),pct(a.p_14_gt_13),T('Latent rates','与 13 次组比较'),'accent'),stat(T('Population rate','总体速率'),fmt(a.mu,4),T('Posterior mean','后验均值')))+
 '<h3>'+T('Leave out one group','整组留出验证')+'</h3>'+mini(T('This total','所选总数'),lo.nll/10,fmt(lo.nll,3))+
 mini(T('Average loss','平均损失'),a.loo_nll/10,fmt(a.loo_nll,3),'#8b779f')+
 cap(T('Loss in nats per omitted group, scale 0–10. Each prediction refits the model on the other 49 groups. Lower is better.','单位为每个留出组的负对数损失（nat），图示范围为 0 至 10。用其他 49 组重新拟合，越低越好。'))+
 cap(priordesc())))+
 panel(heading(T('All 22 distinct counts','全部 22 个不同计数'))+table([T('Position','排名'),T('Events','事件数'),T('Groups','组数'),T('Weak','弱先验'),T('Historical','历史'),T('Discounted','折扣'),T('50% mixture','混合 50%')],D.ranks.map(x=>[rank(x),x.count,x.frequency,...priors.map(p=>fmt(x[p],4))]),idx));
}
const populations=()=>[['gamma',T('Gamma','伽马分布')],['extra_zeros',T('25% structural zeros','25% 结构性零')]];
const targets=()=>state.pop==='gamma'?[1,2,3,4,5,6,8]:[1,4,6];
function adjust(k){if(k==='pop'&&!targets().includes(state.mu))state.mu=4}
function selectors(){
 return [options('pop',T('Rate population','真实速率分布'),populations()),options('n',T('Groups','组数'),[[8,8],[50,50]]),options('mu',T('True mean','真实均值'),targets().map(v=>[v,v])),menu('mix',T('Compare with weak prior','与弱先验比较'),Object.entries(names()).filter(x=>x[0]!=='weak'))];
}
const simcell=()=>D.simulation.filter(r=>r.population===state.pop&&r.groups===state.n&&r.true_mu===state.mu);
const meaning=()=>T('Relative to the weak prior, a negative difference favours the selected model. Each comparison pairs the same 2,000 independent training panels. The Monte Carlo standard error (MCSE) reflects simulation noise.','与弱先验相比，负差值表示所选模型损失较低。每项比较都在相同的 2,000 组独立模拟面板上配对进行。蒙特卡洛标准误（MCSE）衡量模拟波动。');
function simulation(){
 const rows=simcell(),c=rows.find(r=>r.prior===state.mix);
 const compare=D.simulation.filter(r=>r.groups===state.n&&r.prior===state.mix&&r.population===state.pop);
 const j=targets().indexOf(state.mu);
 downloadRows=rows;
 const scale=Math.max(...compare.map(r=>Math.abs(r.delta_log_vs_weak)),.0001);
 const colors=compare.map(x=>x.delta_log_vs_weak>0?'var(--bad)':'var(--good)');
 return intro(T('03   /   Predict a new group','03   /   预测一个新组'),T('When does borrowing improve the forecast?','什么情况下借用历史信息更有帮助？'),T('Seven models see the same panels. Each predicts the probabilities of 0, 1, 2, 3, 4 or 5+ events over one period for an unseen group. The simulation knows the true distribution.','七个模型看到完全相同的训练面板，预测新组在一期内发生 0、1、2、3、4、5 次及以上事件的概率。模拟里知道真实分布。'))+
 tools(...selectors())+
 layout(panel(heading(T('Change in excess log loss','超额对数损失之差'),exportLink())+
 stats(stat(T('Difference','差值'),signed(c.delta_log_vs_weak,5),T('Nats / new group','nat / 新组'),c.delta_log_vs_weak>0?'bad':'good'),stat('MCSE',fmt(c.delta_log_mcse,5),T('Paired','配对')),stat(T('Interval coverage','区间覆盖率'),pct(c.mu95_coverage),T('Nominal 95%','名义 95%')))+
 compare.map((r,i)=>mini((i===j?'● ':'')+'μ = '+r.true_mu,Math.abs(r.delta_log_vs_weak)/scale,signed(r.delta_log_vs_weak,5),colors[i])).join('')+cap(T('Bar length shows absolute change. Signs show direction. The dot marks the selected population.','条形长度代表绝对差异，正负号表示方向。圆点标出所选均值。'))+cap(meaning())),
 panel(heading(T('What is being measured?','指标怎么读？'))+
 choiceCard2(T('Prediction quality','预测质量'),fmt(c.excess_log,5),T('Expected excess log loss against the true future distribution. Zero is ideal.','相对真实未来分布的期望超额对数损失，越接近零越好。'))+
 choiceCard2(T('Uncertainty in the mean','总体均值的不确定性'),fmt(Math.round(c.mu95_coverage*c.replicates),0)+' / 2,000',T('How often the 95% posterior interval for the population mean contains the fixed truth. This follow-up check is separate from predictive coverage.','总体均值的 95% 后验区间包含固定真值的次数。该追加检验不同于未来预测区间的覆盖率。'))+
 note(T('When 25% of groups have a structurally zero rate, the remaining groups have higher means so the overall mean stays fixed.','当 25% 的组速率固定为零时，其余组的平均速率提高，因此总体均值保持不变。'))))+
 panel(heading(T('All seven models for this population','该情景的全部七个模型'))+table([T('Model','模型'),T('Mean RMSE','均值 RMSE'),T('Excess loss','超额损失'),T('95% coverage','95% 覆盖率'),T('Mean P(5+)','平均 P(5+)'),T('History mass','历史成分权重')],rows.map(r=>[names()[r.prior],fmt(r.mu_rmse,4),fmt(r.excess_log,5),pct(r.mu95_coverage),pct(r.mean_p5),r.history_mean==null?'–':pct(r.history_mean,3)]),rows.indexOf(c))+
 cap(T('The number on each mixture is its starting historical weight. The final column averages its updated weight across panels. Each training group contributes two exposure units.','混合模型的百分比表示历史成分的初始权重，末列为更新后权重的跨面板均值。每个训练组观察两期。')));
}
function choiceCard2(t,v,d){return '<div class="choiceCard"><h3>'+t+'</h3><strong>'+v+'</strong><div class="small">'+d+'</div></div>'}
function cost(){
 const c=simcell().find(r=>r.prior===state.mix);
 const rows=D.costs.filter(r=>r[0]===state.pop&&r[1]===state.n&&r[2]===state.mu).map(([population,groups,true_mu,prior,miss_cost,alert_rate,regret,delta,mcse])=>({population,groups,true_mu,prior,miss_cost,alert_rate,regret,delta,mcse}));
 const row=(v,k=state.mix)=>rows.find(r=>r.miss_cost===v&&r.prior===k);
 const cur=row(state.cost),base=row(state.cost,'weak'),level=1/(1+state.cost);
 const costLabel=T('Cost of missing 5+ events','漏报 5 次及以上的成本');
 downloadRows=rows;
 return intro(T('04   /   Reprice the alert','04   /   重估告警代价'),T('Same forecast, different action','保持预测不变，改变行动门槛'),T('An unnecessary alert costs one unit. Set the cost of missing a group with at least five events. Trigger an alert only when the predictive probability exceeds the threshold.','误报成本固定为 1。调整漏掉一个至少发生 5 次事件的组所需承担的代价。只有模型预测概率严格超过门槛时才告警。'))+
 tools(...selectors(),options('cost',costLabel,ratios.map(v=>[v,v])))+
 layout(panel(heading(T('Alert frequency','告警频率'),exportLink())+
 stats(stat(T('Threshold','告警门槛'),pct(level),T('1 / (1 + miss cost)','1 / (1 + 漏报成本)'),'accent'),stat(T('True P(5+)','真实 P(5+)'),pct(c.true_p5),T('One future group','一个未来新组')))+
 mini(names().weak,base.alert_rate,pct(base.alert_rate),'var(--soft)')+mini(names()[state.mix],cur.alert_rate,pct(cur.alert_rate))+
 cap(T('Fraction of training panels that trigger an alert for a new group. With known truth, the cheaper action is ','在全部训练面板中，对新组发出告警的比例。若知道真实分布，更省成本的决策为 ')+T(c.true_p5>level?'alert.':'no alert.',c.true_p5>level?'告警。':'不告警。'))+
 tip(T('Expected cost of alerting is 1 − P(5+). Silence costs the missed-event penalty times P(5+). Regret measures the extra cost compared with knowing the true probability.','告警的期望成本为 1 − P(5+)，不告警的期望成本为漏报代价乘 P(5+)。后悔值衡量相对已知真概率时最优行动的额外代价。'))),
 panel(heading(T('Effect relative to the weak prior','相对弱先验的变化'))+choiceCard2(T('Change in expected cost','期望成本之差'),signed(cur.delta,5),T('Hypothetical units per new group. Paired MCSE ','每个新组的假设成本单位。配对标准误 ')+fmt(cur.mcse,5))+
 choiceCard2(T('Change in log loss','对数损失之差'),signed(c.delta_log_vs_weak,5),T('Nats per new group. The distribution score stays fixed as costs change.','单位为 nat / 新组。改变成本并不改变分布评分。'))+
 note(T('The original design used a miss cost of 2. Other costs are a sensitivity analysis on the same simulated panels.','原始设计把漏报代价设为 2，其余成本是假设变化后的追加分析，沿用原模拟面板。'))),'equal')+
 panel(heading(T('All missed-event costs','不同漏报成本下的比较'))+table([T('Cost','成本'),T('Threshold','门槛'),T('Weak regret','弱先验后悔值'),T('Model regret','模型后悔值'),T('Change','差值'),'MCSE'],ratios.map(v=>[v,pct(1/(1+v)),fmt(row(v,'weak').regret,5),fmt(row(v).regret,5),signed(row(v).delta,5),fmt(row(v).mcse,5)]),ratios.indexOf(state.cost))+cap(meaning()));
}
function evidence(){
 const data=D.borrowing.filter(r=>r.mu<=12),idx=data.findIndex(r=>r.mu===state.known),q=data[idx];
 downloadRows=data;
 const s=['mix10','mix50','mix90'].map((k,j)=>({label:names()[k],values:take(data,k),color:['var(--alt)','var(--accent)','#66678d'][j]}));
 return intro(T('05   /   Mixture weights','05   /   混合权重'),T('How much weight does the historical prior get?','历史成分会得到多少权重？'),T('This calculation assumes the population mean is known exactly. Change the mean to see which prior assigns more density to it. Finite-panel estimates in the simulation answer a different question.','本页假定总体均值已知。调整均值，查看两种先验分别在该处赋予多少密度。模拟实验的有限样本结果则对总体均值的不确定性进行了积分。'))+
 tools(options('known',T('Known population mean','已知总体均值'),[1,2,3,4,5,6,7,8,9,10,11,12].map(v=>[v,v])))+
 layout(panel(heading(T('Conditional historical weight','给定均值时的历史成分权重'),exportLink())+stats(...['mix10','mix50','mix90'].map(k=>stat(names()[k],pct(q[k],2),T('At μ = ','当 μ = ')+state.known,k==='mix50'?'accent':'')))+trend(T('Conditional weight by mean','权重随均值的变化'),data.map(r=>Number.isInteger(r.mu)&&r.mu%2===0?r.mu:null),s,0,1,x=>pct(x,0),idx,4,false)+cap(T('Horizontal axis shows the known population mean. Legend values give initial historical mass.','横轴为已知总体均值，图例为历史成分的初始权重。'))),
 panel(heading(T('Why the curve bends','为什么曲线会转向？'))+choiceCard2(T('Log density ratio','对数密度比'),signed(q.log_density_ratio,3),T('Historical Gamma(36, 6) versus weak Gamma(1, 1), with rate parameterisation. A positive value favours history.','历史 Gamma(36, 6) 对比弱 Gamma(1, 1)，第二个参数为率。正数表示历史成分密度更大。'))+
 note(T('With equal starting weights, the history density is higher between 3.778 and 11.676. The weight peaks at 7, even though the historical mean is 6.','先验各占一半时，历史密度仅在 3.778 和 11.676 之间更高。历史均值虽为 6，权重却在 7 达到峰值。'))+cap(T('The weight compares two assumed distributions. It cannot certify the reliability of historical information.','该权重只比较这两种假设分布，不能认证历史信息是否可靠。'))));
}
function page(){return ({exposure,ties,simulation,cost,evidence})[state.page]()}
