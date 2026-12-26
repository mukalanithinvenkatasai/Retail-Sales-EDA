import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='whitegrid')

# Load
df = pd.read_csv('retail_pp.csv', encoding='latin1')
print(df.shape)
df.info()

# Clean text first, then remove duplicates
text_columns = ['product', 'category', 'region', 'sales_channel', 'payment_method', 'order_status']
for col in text_columns:
    df[col] = df[col].astype('string').str.strip().str.title()
df = df.drop_duplicates().copy()

# Dates and invalid records
df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
print('Invalid/missing dates:', df['order_date'].isna().sum())
invalid = (df['quantity'] <= 0) | (df['unit_price'] <= 0)
df = df.loc[~invalid].copy()

# Missing values
df['product'] = df['product'].fillna('Unknown Product')
df['region'] = df['region'].fillna('Unknown Region')
df['discount_pct'] = df['discount_pct'].fillna(0)
df['customer_rating'] = df['customer_rating'].fillna(df['customer_rating'].median())
df['sales_amount'] = (df['quantity'] * df['unit_price'] * (1 - df['discount_pct'])).round(2)

# Features
df['year_month'] = df['order_date'].dt.to_period('M').astype(str).where(df['order_date'].notna())
df['order_value_band'] = pd.cut(df['sales_amount'], bins=[0, 1000, 5000, 10000, np.inf],
                                labels=['Under 1,000', '1,000-5,000', '5,000-10,000', 'Above 10,000'])

# Final quality check
print(df.isna().sum())
print('Duplicate rows:', df.duplicated().sum())

# Analysis: leave out cancelled and returned orders
print(df['order_status'].value_counts())
sales = df[~df['order_status'].isin(['Cancelled', 'Returned'])]
print('Total orders:', sales['order_id'].nunique())
print('Total sales: {:,.2f}'.format(sales['sales_amount'].sum()))
print('Average sale per row: {:,.2f}'.format(sales['sales_amount'].mean()))
print('Average rating:', round(df['customer_rating'].mean(), 2))

def bar_chart(data, title, filename):
    plt.figure(figsize=(10, 6))
    bars = plt.bar(data.index.astype(str), data.values)
    plt.bar_label(bars, fmt='%.0f')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

monthly = sales.groupby('year_month')['sales_amount'].sum()
plt.figure(figsize=(15, 5))
monthly.plot(marker='o', title='Monthly sales')
plt.tight_layout()
plt.savefig('monthly_sales.png')
plt.close()

region = sales.groupby('region')['sales_amount'].sum().sort_values(ascending=False)
bar_chart(region, 'Sales by region', 'region_sales.png')
bar_chart(sales['sales_channel'].value_counts(), 'Orders by sales channel', 'channel_orders.png')
print('Top region:', region.idxmax())
