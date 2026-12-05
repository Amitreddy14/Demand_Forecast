"""Profile the raw M5 files. Produces reports/raw_profile.json; numbers quoted in docs/01_schema_and_data_design.md come from here."""
import pandas as pd, numpy as np, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
R=str(ROOT/"data"/"raw")+"/"
cal=pd.read_csv(R+"calendar.csv",parse_dates=["date"])
pr=pd.read_csv(R+"sell_prices.csv",dtype={"store_id":"category","item_id":"category"})
s=pd.read_csv(R+"sales_train_evaluation.csv")
ids=["id","item_id","dept_id","cat_id","store_id","state_id"]
out={}
out["series"]=len(s); out["items"]=s.item_id.nunique(); out["depts"]=s.groupby("cat_id").dept_id.nunique().to_dict()
out["items_per_dept"]=s.drop_duplicates("item_id").groupby("dept_id").size().to_dict()
out["stores_per_state"]=s.drop_duplicates("store_id").groupby("state_id").store_id.apply(list).to_dict()
dcols=[c for c in s.columns if c.startswith("d_")]
out["days_sales"]=len(dcols); out["cal_range"]=[str(cal.date.min().date()),str(cal.date.max().date()),len(cal)]
out["weeks_cal"]=cal.wm_yr_wk.nunique()
out["event_types"]=pd.concat([cal.event_type_1,cal.event_type_2]).value_counts().to_dict()
out["n_event_days"]=int(cal.event_name_1.notna().sum()); out["n_events_distinct"]=int(pd.concat([cal.event_name_1,cal.event_name_2]).nunique())
out["two_event_days"]=int(cal.event_name_2.notna().sum())
out["price_rows"]=len(pr); out["price_weeks"]=pr.wm_yr_wk.nunique()
out["price_pairs"]=int(pr.groupby(["store_id","item_id"],observed=True).ngroups)
X=s[dcols].to_numpy(np.int32)
out["zero_share"]=float((X==0).mean()); out["total_units"]=int(X.sum())
# first sale vs first price
first_sale=(X>0).argmax(1)
out["series_never_sold"]=int((X.sum(1)==0).sum())
c=cal.iloc[:len(dcols)]
# weekday pattern by category
tot=pd.DataFrame(X.T, index=c.date)
cat=s.cat_id.values
wd={}
for k in np.unique(cat):
    daily=X[cat==k].sum(0)
    df=pd.DataFrame({"u":daily,"wd":c.weekday.values})
    m=df.groupby("wd").u.mean(); wd[k]=(m/m.mean()).round(3).to_dict()
out["weekday_index"]=wd
# monthly seasonality (full years 2012-2015)
mo={}
for k in np.unique(cat):
    df=pd.DataFrame({"u":X[cat==k].sum(0),"m":c.month.values,"y":c.year.values})
    df=df[df.y.between(2012,2015)]; m=df.groupby("m").u.mean(); mo[k]=(m/m.mean()).round(3).to_dict()
out["month_index"]=mo
# christmas closure
xmas=c.index[(c.date.dt.month==12)&(c.date.dt.day==25)]
out["xmas_total_units"]=[int(X[:,i].sum()) for i in xmas]
# weekly totals
wk=pd.DataFrame({"u":X.sum(0),"w":c.wm_yr_wk.values}).groupby("w").u.agg(["sum","size"])
out["weeks_sales"]=len(wk); out["partial_weeks"]=wk[wk["size"]<7]["size"].to_dict()
out["weekly_total"]=wk["sum"].tolist()
# price changes per pair
pr=pr.sort_values(["store_id","item_id","wm_yr_wk"])
chg=pr.groupby(["store_id","item_id"],observed=True).sell_price.apply(lambda v:(v.diff()!=0).sum()-1)
out["price_changes_median"]=float(chg.median()); out["pairs_no_change"]=int((chg==0).sum())
json.dump(out,open(ROOT/"reports"/"raw_profile.json","w"),default=str)
print(json.dumps({k:v for k,v in out.items() if k!="weekly_total"},default=str,indent=0))
