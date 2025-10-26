import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


try:
    data = pd.read_csv("Data.csv")
    series = pd.read_csv("Series.csv")
    country = pd.read_csv("Country.csv")
except FileNotFoundError as e:
    print(f"Error: {e}")
    exit(1)

data.columns = [col.replace('.', '') for col in data.columns]
series.columns = [col.replace('.', '') for col in series.columns]
country.columns = [col.replace('.', '') for col in country.columns]

id_vars = ['CountryName', 'CountryCode', 'IndicatorName', 'IndicatorCode']
value_vars = [col for col in data.columns if col.isdigit()]
data_long = pd.melt(data, id_vars=id_vars, value_vars=value_vars, 
                   var_name='Year', value_name='Value')

data_long = data_long.merge(series[['SeriesCode', 'Topic', 'IndicatorName']], 
                           left_on='IndicatorCode', right_on='SeriesCode', how='left')


edu_gender_data = data_long[data_long['Topic'].str.contains("Education|Gender", case=False, na=False)].copy()


edu_gender_data['Value'] = pd.to_numeric(edu_gender_data['Value'], errors='coerce')
edu_gender_data['Year'] = pd.to_numeric(edu_gender_data['Year'], errors='coerce')
edu_gender_data = edu_gender_data.dropna(subset=['Value', 'Year'])

print(f"Total education/gender records: {len(edu_gender_data)}")


gpi_data = edu_gender_data[edu_gender_data['IndicatorName_y'].str.contains("Gender Parity Index", case=False, na=False)]


latest_year = gpi_data['Year'].max()
latest_gpi = gpi_data[gpi_data['Year'] == latest_year]

print(f"\n=== Gender Parity Index ({latest_year}) ===")
gpi_summary = latest_gpi.groupby('IndicatorName_y')['Value'].agg(['mean', 'count']).round(3)
print(gpi_summary)


education_indicators = [
    'primary', 'secondary', 'tertiary', 'completion', 'literacy'
]

edu_attainment = edu_gender_data[
    edu_gender_data['IndicatorName_y'].str.contains('|'.join(education_indicators), case=False, na=False)
]


tertiary_female = edu_gender_data[
    edu_gender_data['IndicatorName_y'].str.contains("tertiary.*female", case=False, na=False)
]

tertiary_male = edu_gender_data[
    edu_gender_data['IndicatorName_y'].str.contains("tertiary.*male", case=False, na=False)
]

gpi_tertiary = gpi_data[gpi_data['IndicatorName_y'].str.contains("tertiary", case=False, na=False)]

if not gpi_tertiary.empty:

    latest_gpi_tertiary = gpi_tertiary[gpi_tertiary['Year'] == gpi_tertiary['Year'].max()]
    top_countries = latest_gpi_tertiary.nlargest(10, 'Value')[['CountryName', 'Value']]
    
    print(f"\n=== Top 10 Countries - Tertiary Education Gender Parity ===")
    for _, row in top_countries.iterrows():
        print(f"{row['CountryName']}: {row['Value']:.3f}")


plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
sample_countries = ['India', 'United States', 'Germany', 'Brazil', 'South Africa']
for country_name in sample_countries:
    country_gpi = gpi_tertiary[gpi_tertiary['CountryName'] == country_name]
    if not country_gpi.empty:
        plt.plot(country_gpi['Year'], country_gpi['Value'], marker='o', label=country_name)

plt.title('Tertiary Education Gender Parity Index Trends')
plt.xlabel('Year')
plt.ylabel('GPI (Female/Male)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 2)
if not latest_gpi_tertiary.empty:
    plt.hist(latest_gpi_tertiary['Value'], bins=20, alpha=0.7, color='skyblue')
    plt.axvline(x=1.0, color='red', linestyle='--', label='Perfect Parity')
    plt.title(f'GPI Distribution - Tertiary Education ({latest_year})')
    plt.xlabel('Gender Parity Index')
    plt.ylabel('Number of Countries')
    plt.legend()

plt.subplot(2, 2, 3)

if isinstance(country, pd.DataFrame) and 'Region' in country.columns:
    regional_data = latest_gpi_tertiary.merge(country[['CountryCode', 'Region']], 
                                            on='CountryCode', how='left')
    regional_avg = regional_data.groupby('Region')['Value'].mean().sort_values(ascending=False)
    regional_avg.plot(kind='bar', color='lightcoral')
    plt.title('Average GPI by Region - Tertiary Education')
    plt.ylabel('Average GPI')
    plt.xticks(rotation=45)
else:
  
    top_10_countries = latest_gpi_tertiary.nlargest(10, 'Value')
    plt.barh(range(len(top_10_countries)), top_10_countries['Value'], color='lightcoral')
    plt.yticks(range(len(top_10_countries)), top_10_countries['CountryName'])
    plt.title('Top 10 Countries - Tertiary Education GPI')
    plt.xlabel('Gender Parity Index')

plt.subplot(2, 2, 4)
education_levels = ['primary', 'secondary', 'tertiary']
gpi_by_level = []

for level in education_levels:
    level_data = latest_gpi[latest_gpi['IndicatorName_y'].str.contains(level, case=False, na=False)]
    if not level_data.empty:
        gpi_by_level.append(level_data['Value'].mean())
    else:
        gpi_by_level.append(0)

plt.bar(education_levels, gpi_by_level, color=['lightblue', 'lightgreen', 'lightyellow'])
plt.title('Average GPI by Education Level')
plt.ylabel('Average GPI')
plt.axhline(y=1.0, color='red', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()

print(f"\n=== Education & Gender Equality Summary ===")
print(f"Countries analyzed: {edu_gender_data['CountryName'].nunique()}")
print(f"Years covered: {int(edu_gender_data['Year'].min())} - {int(edu_gender_data['Year'].max())}")
print(f"Education indicators: {edu_attainment['IndicatorName_y'].nunique()}")
print(f"Available country columns: {country.columns.tolist() if isinstance(country, pd.DataFrame) else 'Not a DataFrame'}")

if not gpi_tertiary.empty:
    avg_gpi = latest_gpi_tertiary['Value'].mean()
    countries_above_parity = (latest_gpi_tertiary['Value'] > 1.0).sum()
    total_countries = len(latest_gpi_tertiary)
    
    print(f"\nKey Insights:")
    print(f"- Average tertiary education GPI: {avg_gpi:.3f}")
    print(f"- Countries with female advantage: {countries_above_parity}/{total_countries} ({countries_above_parity/total_countries*100:.1f}%)")
    print(f"- Perfect parity (GPI = 1.0): {'Achieved' if any(abs(latest_gpi_tertiary['Value'] - 1.0) < 0.01) else 'Not achieved'}")