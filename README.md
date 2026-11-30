# Uczenie maszynowe i sztuczna inteligencja w działaniu: krajobraz metod i zastosowań

**Studia podyplomowe „Sztuczna inteligencja i analiza danych w Pythonie”** · Politechnika Gdańska

**Autor:** Patryk Jarmużewski

## Projekt: Credit scoring w krajobrazie uczenia maszynowego

Przedmiot kończył się testem. Ten projekt powstał, żeby przećwiczyć jego treść w praktyce. Na jednym problemie, ocenie ryzyka kredytowego, przechodzi przez całą mapę uczenia maszynowego z wykładu.

📓 [`credit_scoring_krajobraz_ML.ipynb`](credit_scoring_krajobraz_ML.ipynb)

| Gałąź krajobrazu ML | Co jest w notatniku |
|---|---|
| Uczenie nadzorowane: klasyfikacja | Przewidywanie, czy kredyt nie zostanie spłacony |
| Funkcja kosztu i metoda gradientu | Regresja logistyczna napisana od zera w NumPy (log loss, gradient prosty) i porównana ze scikit-learn |
| Różne sposoby uogólniania | Regresja logistyczna, drzewo decyzyjne, las losowy, k-NN, 5-krotna walidacja krzyżowa |
| Miary wydajności | Macierz pomyłek, precyzja, czułość, F1, ROC AUC, Gini, koszt błędnych decyzji |
| Przeuczenie | Wynik na zbiorze uczącym i w walidacji w zależności od głębokości drzewa |
| Inżynieria cech | One-hot encoding, standaryzacja z-score, przedziały, WoE i IV |
| Karta scoringowa | Punkty bazowe i punkty za kategorie (600 pkt = szanse 50:1, PDO = 20) |
| Uczenie nienadzorowane | PCA, segmentacja k-means (silhouette), wykrywanie anomalii (Isolation Forest) |

## Najważniejsze wyniki

| Model | ROC AUC (test) | Gini |
|---|---:|---:|
| **Regresja logistyczna** | **0,810** | **0,62** |
| Las losowy | 0,792 | 0,59 |
| Karta scoringowa (WoE, 9 zmiennych) | 0,782 | 0,57 |
| k-NN (k=25) | 0,776 | 0,55 |
| Drzewo decyzyjne (głęb. 4) | 0,672 | 0,34 |

- **Własna implementacja metody gradientu** daje praktycznie ten sam model co scikit-learn (AUC 0,809 wobec 0,810, korelacja wag 0,998).
- **Próg decyzji trzeba dobrać do kosztów.** Przy koszcie 5:1 (zły kredyt udzielony vs dobry klient odrzucony) próg ok. 0,25 zamiast 0,5 podnosi czułość z 0,51 do 0,86 i obniża łączny koszt błędów o ok. 40%.
- **Przeuczenie.** Drzewo bez ograniczeń osiąga AUC ≈ 1,0 na zbiorze uczącym, ale gorzej wypada w walidacji. Najlepsza głębokość to 4.
- **Karta scoringowa** jest prawie tak skuteczna jak najlepszy model i w pełni wyjaśnialna. Odsetek złych kredytów spada z 62% w najniższym kwintylu score do 4% w najwyższym.
- **Bez etykiety** k-means wydziela głównie segment dużych i długich kredytów, w którym złych kredytów jest więcej (43% wobec 26%). Dobrych i złych klientów nie rozdziela jednak tak dobrze jak model nadzorowany.

## Dane

[Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), UCI Machine Learning Repository, licencja CC BY 4.0. Zbiór ma 1000 kredytów, 20 cech i 30% kredytów niespłaconych. Plik `german_credit.csv` to wersja z czytelnymi etykietami kategorii.

## Uruchomienie

```bash
pip install -r requirements.txt
jupyter notebook credit_scoring_krajobraz_ML.ipynb
```

**Technologie:** Python, NumPy, pandas, matplotlib, scikit-learn
