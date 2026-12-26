# Roadmapa

Główny plan pracy jest prowadzony w osobnym dokumencie planistycznym, poza tym repozytorium.
Ta roadmapa jest jego skrótem.

Analiza literatury i pisanie pracy przebiegają równolegle z tworzeniem kodu, poza tym repozytorium.
Podane terminy są propozycjami. Ostateczny termin złożenia pracy to koniec czerwca 2027.

| Etap | Zakres | Proponowany termin | Status |
|---:|---|---|---|
| 0 | Repozytorium i roadmapa | 10.01.2027 | zakończony |
| 1 | Decyzje i sprawdzenie nowości rozwiązania | 17.01.2027 | w dyskusji |
| 2 | Definicje D, Q, U, bramka i protokół oceny | 31.01.2027 | w dyskusji (jest wersja robocza, z zasadami strojenia) |
| 3 | Szkielet kodu i dane syntetyczne | 14.02.2027 | zakończony |
| 4 | Modele bazowe i prosta fuzja | 28.02.2027 | zakończony na danych syntetycznych: modele bazowe, podział w czasie, korekta kalibracji, stały krok i proste punkty odniesienia; [wyniki na ziarnach rozwojowych](METHOD.md#sprawdzenie-czy-zmienianie-wag-się-opłaca) |
| 5 | Rozdział teoretyczny, pierwsza wersja | 7.03.2027 | nierozpoczęty |
| 6 | Metody porównawcze z literatury i zbiór Elec2 | 21.03.2027 | w toku: stacking, ważenie według straty, DMA, QP-Bayes i BOA gotowe i [sprawdzone na ziarnach rozwojowych](METHOD.md#sprawdzenie-stały-krok-na-tle-metod-porównawczych); Elec2 wczytany i [sprawdzony na okresie strojenia](ELEC2.md) z dwiema wersjami cech, także dla [10 ziaren modeli bazowych](ELEC2.md#odporność-na-ziarno-modeli-bazowych); siatki wszystkich metod poszerzone do 24 ustawień; cechy, siatki, $\delta$ i zasady wyboru ustawień czekają na potwierdzenie promotorki, okres testowy nieużyty |
| 7 | Mechanizm autorski: sygnały, bramka, ablacje na danych syntetycznych | 4.04.2027 | nierozpoczęty, czeka na rozmowę z promotorką |
| 8 | Rozdział o metodzie | 11.04.2027 | nierozpoczęty |
| 9 | Pozostałe dane rzeczywiste: NBA; Bank Marketing i BAF opcjonalnie* | 18.04.2027 | w toku: NBA pobrany, skontrolowany i [sprawdzony na okresie strojenia](NBA.md), także dla 10 ziaren modeli bazowych; cechy, podział i reguła dotycząca absencji czekają na potwierdzenie promotorki, sezony testowe nieużyte; Bank Marketing skontrolowany i [sprawdzony na okresie strojenia](BANK.md), także dla 10 ziaren, cechy i podział czekają na potwierdzenie promotorki, okres testowy nieużyty; BAF nierozpoczęty |
| 10 | Audyt, pełne eksperymenty, analiza | 16.05.2027 | nierozpoczęty |
| 11 | Wyniki, wnioski, pełny tekst dla promotorki | 30.05.2027 | nierozpoczęty |
| 12 | Poprawki i formalności | 13.06.2027 | nierozpoczęty |
| 13 | Złożenie pracy | 20.06.2027 | nierozpoczęty |

\* Zbiorów jest pięć: główne to dane syntetyczne, Elec2 i NBA, a opcjonalne to Bank Marketing i BAF. Z sześciu wariantów BAF
rozważane są dwa: Base i V. Podziału na główne i opcjonalne nie potwierdziła jeszcze promotorka.

Metody z literatury i Elec2 są przed sygnałami i bramką, ponieważ definicje D, Q, U i reguła bramki wymagają
najpierw rozmowy z promotorką.

## Końcowe eksperymenty na NBA: dwa dodatkowe kroki

**Status: zaplanowane, niezaimplementowane.** Oba dotyczą [absencji graczy](NBA.md#absencje-dryf-czy-szum). Jeśli absencje okażą
się szumem, oba kroki będą krótkie, a brak efektu też podamy.

**a) Bramka przy małych i dużych absencjach.** Porównujemy bramkę z innymi metodami osobno dla dwóch grup paczek w sezonach
testowych.

- Grupy: paczki poniżej i powyżej mediany indeksu absencji w tym samym sezonie.
- Główna liczba: przewaga bramki w paczkach o dużych absencjach minus jej przewaga w paczkach o małych, z przedziałem 95%.
- Dodatkowo opisujemy paczki tuż po największych skokach indeksu.
- Grupy i porównania zapisujemy **przed otwarciem** sezonów testowych.

**b) Modele, które wiedzą o absencjach.** Druga wersja modeli bazowych dostaje jedną cechę więcej na zespół, znaną przed
meczem: udział minut, których zabrakło w **poprzednim** meczu zespołu.

- Pytanie: czy wiedza o zmianie pomaga bardziej niż dostosowywanie wag?
- Cztery warianty: stałe wagi i bramka, każde bez tej cechy i z nią.
- Przy opóźnieniu etykiet cecha pochodzi z ostatniego meczu, którego dane są już dostępne.

## Oznaczenia

- **Q**: wielkość zysku, czyli o ile proponowane wagi zmniejszyłyby błąd na nowych danych.
- **U**: niepewność tego zysku.
- **D**: zmiana danych widziana przez modele, mierzona na ich predykcjach.
- **Bramka**: reguła, która na podstawie Q, U i D ustala, jak daleko przesunąć wagi w stronę
  propozycji. Zastępuje wcześniejszą regułę lambda.

Wersja robocza definicji jest w [opisie metody](METHOD.md). Nie została jeszcze potwierdzona przez
promotorkę ani zaimplementowana.
