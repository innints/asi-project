# ADR-3: Jak model trafia do usługi i obrazu

## Status
Szkic (Sprint 4)

## O co chodzi
W Sprincie 4 wystawiamy nasz model przez FastAPI w kontenerze Docker. Trzeba było zdecydować, jak przekazywać plik z modelem do działającego API.

## Decyzja
Na razie (do pracy lokalnej w Sprincie 4) nie wrzucamy modelu bezpośrednio do obrazu Dockera. Zamiast tego podpinamy folder z modelem jako wolumen tylko do odczytu (:ro) i podajemy ścieżkę do niego przez zmienną środowiskową MODEL_PATH.

## Plusy i minusy
- Obraz API jest mniejszy i szybciej się przebudowuje, jak coś zmieniamy w kodzie.
- Możemy łatwo podmienić model na inną wersję bez budowania obrazu od zera.
- Przy przejściu na chmurę (Cloud Run) trzeba będzie ten temat jeszcze doprecyzować i zdecydować, jak model ma tam trafiać.
