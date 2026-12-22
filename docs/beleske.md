# Beleške za dokumentaciju

## Random Forest na ModelNet10

- Razlika između validacije (90,8%) i testa (83,9%) većim delom dolazi iz odnosa klasa. U treningu preovlađuju lakše klase (889 stolica, 680 sofa), a test je skoro uravnotežen.
- Petostruka unakrsna validacija na treningu daje 90,8%. Kada se tačnosti po klasama ponderišu odnosom klasa iz testa, dobija se 86,5%. Preostalih oko 3 procentna poena potiče najviše od klasa `night_stand`, `table` i `desk`.
- Zato uz ukupnu tačnost treba prikazati prosečnu tačnost po klasi i macro-F1.
- Četiri test fajla (0,4%) imaju istu CRC-32 vrednost i veličinu kao neki trening fajl. Zvanična podela se ne menja, radi poređenja sa literaturom.
- Najčešće zamene na testu (seed 0): table → desk (16), dresser ↔ night_stand (10 i 13), bathtub → bed (12), desk → sofa (12).
- Šest isprobanih konfiguracija razlikuje se na validaciji za najviše 4 od 399 objekata, pa izbor parametara nije presudan.
