import pandas as pd
import numpy as np

CSV_FILE='output/features.csv'
EXPECTED_ROWS=1000
EXPECTED_FEATURES=200

def main():
    df=pd.read_csv(CSV_FILE)
    print('========== KIEM TRA CSV ==========')
    print('\n1. Kich thuoc:')
    print('So anh:',len(df)); print('So cot:',len(df.columns))
    print('\n2. Anh trung:'); print('So ten anh trung:',df['image_name'].duplicated().sum())
    print('\n3. Gia tri thieu:'); print('So gia tri thieu:',df.isnull().sum().sum())
    features=df.drop(columns=['image_name']).to_numpy(dtype=float)
    print('\n4. NaN va Inf:'); print('NaN:',np.isnan(features).sum()); print('Inf:',np.isinf(features).sum())
    groups={g:[c for c in df.columns if c.startswith(g+'_')] for g in ('HSV','LBP','HU','GLCM')}
    print('\n5. So chieu:')
    for g,cols in groups.items(): print(g,':',len(cols))
    lbp_sum=df[groups['LBP']].sum(axis=1)
    hsv_sum=df[groups['HSV']].sum(axis=1)
    print('\n6. Histogram normalization:')
    print('LBP sum min/max:',lbp_sum.min(),lbp_sum.max(),'all=1:',np.allclose(lbp_sum,1.0))
    print('HSV sum min/max:',hsv_sum.min(),hsv_sum.max(),'all=1:',np.allclose(hsv_sum,1.0))
    print('\n7. GLCM:'); print(df[groups['GLCM']].describe())
    correct_dims=(len(groups['HSV'])==128 and len(groups['LBP'])==59 and len(groups['HU'])==7 and len(groups['GLCM'])==6)
    valid=(len(df)==EXPECTED_ROWS and len(df.columns)==EXPECTED_FEATURES+1 and
           df['image_name'].duplicated().sum()==0 and df.isnull().sum().sum()==0 and
           np.isfinite(features).all() and correct_dims and np.allclose(lbp_sum,1.0) and np.allclose(hsv_sum,1.0))
    print('\n========== KET LUAN ==========')
    print('DU LIEU HOP LE!' if valid else 'CAN KIEM TRA LAI DU LIEU!')
    if len(df)!=EXPECTED_ROWS: print(f'Can {EXPECTED_ROWS} rows, hien co {len(df)}')
    if len(df.columns)!=EXPECTED_FEATURES+1: print(f'Can {EXPECTED_FEATURES+1} columns including image_name, hien co {len(df.columns)}')
    if not correct_dims: print('Sai so chieu nhom feature.')
    if not np.allclose(hsv_sum,1.0): print('HSV histogram chua L1-normalized.')
    if not np.allclose(lbp_sum,1.0): print('LBP histogram chua normalized.')

if __name__=='__main__': main()
