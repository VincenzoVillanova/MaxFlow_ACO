# Progetto ACO per Massimo Flusso

Questo progetto implementa **ACO (Ant Colony Optimization)**, un algoritmo ispirato al comportamento cooperativo delle colonie di formiche, applicato alla **ricerca del massimo flusso** in una rete diretta.  
L’obiettivo è stimare il flusso massimo tra una sorgente e un pozzo in un grafo, sfruttando un approccio metaeuristico basato sulla deposizione e sull’evaporazione di feromoni per guidare la ricerca di soluzioni ottimali.

## Installazione librerie
```bash
pip install networkx matplotlib numpy
````

## Come cambiare istanza

Nel file `codice.py`, modificare la riga 22:

```python
NETWORK_NAME = "network_160"  # Cambiare con il nome dell'istanza desiderata
```

Istanze disponibili:
`network_160`, `network_500`, `network_960`, `network_1440`, `...`

## Esecuzione

```bash
python codice.py
```

## Contenuto dello zip

### `codice.py`

Implementazione dell'algoritmo ACO per il problema del massimo flusso.
Esegue 10 run indipendenti e genera grafici di convergenza.

### `relazione.pdf`

Documentazione tecnica del progetto con analisi teorica, implementazione e risultati sperimentali.

### `istanze/`

File di test in formato `.txt` contenenti grafi diretti:

* `network_160.txt`
* `network_500.txt`
* `network_960.txt`
* `network_1440.txt`
* `...`

### `test/`

Immagini PNG con i risultati dei test eseguiti su ogni istanza.
Mostrano grafici di convergenza e statistiche delle performance dell'algoritmo.
