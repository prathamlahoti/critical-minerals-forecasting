import numpy as np
import pandas as pd
from trading import *

df_rf = pd.read_excel('bond_rate.xlsx') # risk free rate
df_point = pd.read_excel('point forecasts.xlsx') # point forecast results
df_point['date'] = pd.to_datetime(df_point['date'])
df_interval = pd.read_excel('interval forecasts.xlsx',usecols=['date','low','high']) # interval forecast results

return2, _, _ = scheme2(df_merge,'Proposed') 
return22, _, _ = scheme22(df_merge, 'Proposed')
pd.DataFrame({'basic': return2, 'interval constraint': return22}, index=['Cumulative Return','Average Return','Sharpe Ratio','No.transactions'])

return3, _, _ = scheme3(df_merge,'Proposed') 
return33, _, _ = scheme33(df_merge, 'Proposed')
pd.DataFrame({'basic': return3, 'interval constraint': return33}, index=['Cumulative Return','Average Return','Sharpe Ratio','No.transactions'])
