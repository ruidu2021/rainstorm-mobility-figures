import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = out = Path(sys.argv[1])
data = d = pd.read_csv(out / "event_city_day_source.csv")

assert not data.duplicated(["definition", "city", "date"]).any()
# Differences smaller than this tolerance are treated as ties.
epsilon = 1e-9
data["share_gain"] = (data.heavy_share_base - data.heavy_share_actual) > epsilon
data["flow_loss"] = data.low_flow_change < -epsilon
data["both"] = data.share_gain & data.flow_loss
process = data.groupby(["definition", "period", "process"]).agg(
    origin_days=("both", "size"), share_gain=("share_gain", "mean"),
    flow_loss=("flow_loss", "mean"), both=("both", "mean")).reset_index()
process.to_csv(OUT / "figure_1a_process_rates.csv", index=False)
rows = []
for (definition, period), values in process.groupby(["definition", "period"]):
    x = values[["both", "share_gain"]].to_numpy()
    subscripts = np.random.default_rng(20261125).integers(len(x), size=(3000, len(x)))
    sampled = x[subscripts].mean(axis=1)
    mean, share = x.mean(axis=0)
    lo, hi = np.quantile(sampled[:, 0], [.025, .975])
    ratios = sampled[sampled[:,1] > 0,0] / sampled[sampled[:,1] > 0,1]
    conditional_lo, conditional_hi = np.quantile(ratios, [.025,.975]) if len(ratios) else (np.nan,np.nan)
    rows.append(dict(definition=definition, period=period, processes=len(x),
                     origin_days=values.origin_days.sum(), estimate=mean, low=lo, high=hi,
                     share_gain=share, flow_loss=values.flow_loss.mean(),
                     conditional=mean/share if share > 0 else np.nan, conditional_low=conditional_lo,
                     conditional_high=conditional_hi))
rates = pd.DataFrame(rows)
rates.to_csv(OUT / "figure_1a_joint_rates.csv", index=False)

assert np.allclose(d.low_flow_change+d.high_flow_change,d.outflow_change)
d["fixed_mix_low_change"]=d.opportunity*d.outflow_change
d["allocation_offset"]=d.low_flow_change-d.fixed_mix_low_change
d["low_share_gain"]=d.allocation_offset>0
d["low_gain"]=d.low_flow_change>0
d["paired_gain"]=d.low_gain&(d.high_flow_change<0)
cols=["low_flow_change","high_flow_change","outflow_change","fixed_mix_low_change",
      "allocation_offset","low_share_gain","low_gain","paired_gain"]
rng=np.random.default_rng(20261119)
rows=[]
for (definition,period), z in d.groupby(["definition","period"]):
 for support,x in [("all",z),("both_groups_5pct",z[z.opportunity.between(.05,.95)])]:
  event=x.groupby("process")[cols].mean()
  draws=event.to_numpy()[rng.integers(len(event),size=(3000,len(event)))].mean(axis=1)
  for j,c in enumerate(cols):
   rows.append([definition,period,support,len(x),len(event),c,event[c].mean(),*np.quantile(draws[:,j],[.025,.975])])
a=pd.DataFrame(rows,columns=["definition","period","support","n_city_days","n_processes","metric","estimate","low","high"])
a.to_csv(out/"destination_counterfactual.csv",index=False)
