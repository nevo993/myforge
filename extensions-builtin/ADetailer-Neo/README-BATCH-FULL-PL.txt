ADetailer-Neo: pełna wersja z batchingiem i zachowanym UI
=======================================================

Paczka zawiera pełne źródła rozszerzenia ADetailer-Neo. Oryginalny
lib_adetailer/ui.py i adetailer_ui_state.json zachowano bajt w bajt z
lokalnego archiwum ADetailer-Neo.zip z katalogu Downloads. Skrypt
scripts/adetailer.py zmodyfikowano, a lib_adetailer/batch.py dodano.
Nie dołączono .git, __pycache__ ani checkpointów Jupytera.

1. Zamknij Forge Neo i zrób kopię istniejącego ADetailer-Neo.
2. Wypakuj folder ADetailer-Neo z archiwum do katalogu extensions.
3. Włącz ADetailer-Neo w Extensions. Wyłącz inne wersje ADetailera.
4. Uruchom Forge Neo. W konsoli sprawdź komunikat [AD-BATCH] LOADED.
5. Settings -> ADetailer -> Inpaint batch size (experimental) = 8.
   Wartość 1 przywraca oryginalną ścieżkę. Domyślne tryby: Shared
   i Batch debug włączony. Shared łączy rozdzielczości kompatybilnych
   masek, co może zmienić crop/zoom; Exact zachowuje ich wymiary.

Przy głównym batch size 2 i dwóch wykrytych twarzach oczekuj dwóch
detekcji i jednego SAMPLER ENTER z actual latent batch=2; detekcja
oraz przygotowanie VAE pozostają pojedyncze. Debug raportuje grupowanie,
oddzielne maski, rozmiary, seedy, wolny VRAM, błędy i redukcję batcha.

Jeśli coś pójdzie nie tak, podeślij wszystkie linie [AD-BATCH].
Dotychczasowe testy symulacyjne i sprawdzenie składni przeszły;
rzeczywistej generacji z checkpointem GPU jeszcze nie sprawdzano.
