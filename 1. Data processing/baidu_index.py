import time
from qdata.baidu_index import get_search_index, get_feed_index, get_news_index
from qdata.baidu_index.common import split_keywords
import pandas as pd
import numpy as np

class BaiduIndex:
    def __init__(self, keywords_list_input:list, cookies_input:str, area_dict_input:dict, start:str, end:str, index_type: str = 'search') -> None:
        self.keywords_list: list = keywords_list_input
        self.cookies: str = cookies_input
        self.data_temp: dict = {'keyword':[],'type':[],'index':[],'date':[], 'area':[]}
        self.area_code_dict: dict = area_dict_input
        self.start_date: str = start
        self.end_date: str = end
        self.index_type: str = index_type

    def __finding(self, area_key:str, area_value:int) -> None:
        if self.index_type == 'search':
            for keywords in split_keywords(self.keywords_list):
                for index in get_search_index(
                        keywords_list=keywords,
                        start_date=self.start_date,
                        end_date=self.end_date,
                        cookies=self.cookies,
                        area=area_value
                ):
                    self.data_temp['keyword'].append(index['keyword'])
                    self.data_temp['type'].append(index['type'])
                    self.data_temp['index'].append(index['index'])
                    self.data_temp['date'].append(index['date'])
                    self.data_temp['area'].append(area_key)
                time.sleep(2)
        elif self.index_type == 'feed':
            for keywords in split_keywords(self.keywords_list):
                for index in get_feed_index(
                        keywords_list=keywords,
                        start_date=self.start_date,
                        end_date=self.end_date,
                        cookies=self.cookies,
                        area=area_value
                ):
                    self.data_temp['keyword'].append(index['keyword'])
                    self.data_temp['type'].append(index['type'])
                    self.data_temp['index'].append(index['index'])
                    self.data_temp['date'].append(index['date'])
                    self.data_temp['area'].append(area_key)
                time.sleep(2)
        elif self.index_type == 'news':
            for keywords in split_keywords(self.keywords_list):
                for index in get_news_index(
                        keywords_list=keywords,
                        start_date=self.start_date,
                        end_date=self.end_date,
                        cookies=self.cookies,
                        area=area_value
                ):
                    self.data_temp['keyword'].append(index['keyword'])
                    self.data_temp['type'].append(index['type'])
                    self.data_temp['index'].append(index['index'])
                    self.data_temp['date'].append(index['date'])
                    self.data_temp['area'].append(area_key)
                time.sleep(2)
        else:
            raise AttributeError(f'index_type参数找不到名为{self.index_type}_index类型的百度指数。')

    def process(self) -> None:
        print('请稍等...')
        area_keys: list = list(self.area_code_dict.keys())
        area_values: list = list(self.area_code_dict.values())
        for ind in range(len(area_values)):
            self.__finding(area_key=area_keys[ind], area_value=int(area_values[ind]))
        result = pd.DataFrame(self.data_temp)
        result.to_excel(f'Baidu{self.index_type.capitalize()}Index_Result.xlsx')

# collect index
keywords_list = [['碳'], ['碳排放'],['碳价'],['碳交易'],['碳排放交易'],['排污权交易'],['低碳经济'],['碳中和'],['碳足迹']]
cookies = """""" # your cookies
area_dict = {'湖北': '906', '全国': '0'}
process_one = BaiduIndex(keywords_list_input=keywords_list, cookies_input=cookies, area_dict_input=area_dict, start='2013-12-01', end='2024-3-31')
process_one.process()

df = pd.read_excel('your saved file')
df.drop('Unnamed: 0', axis=1, inplace=True)
df['date'] = pd.to_datetime(df['date'])
df = df.loc[df['type']=='all']
df.drop('type', axis=1, inplace=True)