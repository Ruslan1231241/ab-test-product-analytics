import numpy as np
import pandas as pd
from scipy import stats

# 1. ГЕНЕРАЦИЯ РЕАЛИСТИЧНЫХ ДАННЫХ ЭКСПЕРИМЕНТА (10 000 пользователей)
np.random.seed(42)
n_users = 10000

df = pd.DataFrame({
    "user_id": range(1, n_users + 1),
    "group": np.random.choice(["A_control", "B_test"], size=n_users, p=[0.5, 0.5]),
    "device": np.random.choice(["Mobile", "Desktop"], size=n_users, p=[0.65, 0.35]),
})

# Моделируем конверсию: в группе B конверсия выше (12.5% против 10.5%)
df["converted"] = np.where(
    df["group"] == "A_control",
    np.random.binomial(1, 0.105, size=n_users),
    np.random.binomial(1, 0.125, size=n_users)
)

# Моделируем сумму покупки (чек) только для тех, кто совершил покупку
df["revenue"] = np.where(
    df["converted"] == 1,
    np.round(np.random.lognormal(mean=8.2, sigma=0.6, size=n_users), 0),
    0
)

# Добавляем немного "грязи" (дубликаты), чтобы показать этап очистки
df = pd.concat([df, df.iloc[:25]], ignore_index=True)

# 2. ОЧИСТКА И ВАЛИДАЦИЯ ДАННЫХ
print(f"Строк до очистки: {len(df)}")
df = df.drop_duplicates(subset=["user_id"])
# Проверяем, нет ли пользователей, попавших сразу в обе группы (пересечение)
overlap = set(df[df["group"] == "A_control"]["user_id"]) & set(df[df["group"] == "B_test"]["user_id"])
df = df[~df["user_id"].isin(overlap)]
print(f"Строк после очистки и валидации групп: {len(df)}\n")

# 3. РАСЧЕТ ПРОДУКТОВЫХ МЕТРИК И СЕГМЕНТАЦИЯ ПО УСТРОЙСТВАМ
summary = df.groupby(["group", "device"]).agg(
    Пользователей=("user_id", "count"),
    Покупок=("converted", "sum"),
    Конверсия_CR_проц=("converted", lambda x: round(x.mean() * 100, 2)),
    Выручка=("revenue", "sum"),
    ARPU=("revenue", lambda x: round(x.mean(), 2)),
    Средний_чек_AOV=("revenue", lambda x: round(x[x > 0].mean(), 2))
).reset_index()

print("=== СВОДКА ПО СЕГМЕНТАМ (УСТРОЙСТВАМ) ===")
print(summary.to_string(index=False))
print("\n")

# 4. ПРОВЕРКА СТАТИСТИЧЕСКИХ ГИПОТЕЗ (A/B-ТЕСТ)
group_a = df[df["group"] == "A_control"]
group_b = df[df["group"] == "B_test"]

# Гипотеза 1: Различие в конверсии (Хи-квадрат / Z-тест для долей)
contingency_table = pd.crosstab(df["group"], df["converted"])
_, p_val_cr, _, _ = stats.chi2_contingency(contingency_table)

cr_a = group_a["converted"].mean() * 100
cr_b = group_b["converted"].mean() * 100

# Гипотеза 2: Различие в среднем чеке покупателей (непараметрический U-тест Манна-Уитни)
rev_a = group_a[group_a["revenue"] > 0]["revenue"]
rev_b = group_b[group_b["revenue"] > 0]["revenue"]
_, p_val_aov = stats.mannwhitneyu(rev_a, rev_b)

print("=== РЕЗУЛЬТАТЫ ПРОВЕРКИ ГИПОТЕЗ (alpha = 0.05) ===")
print(f"Конверсия (CR): Группа A = {cr_a:.2f}% | Группа B = {cr_b:.2f}% | p-value = {p_val_cr:.5f}")
if p_val_cr < 0.05:
    print("-> Вывод по CR: Различие СТАТИСТИЧЕСКИ ЗНАЧИМО. Новая кнопка увеличила конверсию.")
else:
    print("-> Вывод по CR: Статистически значимых различий нет.")

print(f"\nСредний чек (AOV): Группа A = {rev_a.mean():.0f} ₽ | Группа B = {rev_b.mean():.0f} ₽ | p-value = {p_val_aov:.5f}")
if p_val_aov < 0.05:
    print("-> Вывод по AOV: Различие СТАТИСТИЧЕСКИ ЗНАЧИМО.")
else:
    print("-> Вывод по AOV: Статистически значимых различий нет (чек не изменился).")

# Сохраняем итоговый отчет по сегментам в Excel
summary.to_excel("AB_Test_Report.xlsx", index=False)
print("\nОтчет сохранен в файл AB_Test_Report.xlsx")