import networkx as nx
import matplotlib
import numpy as np
import statistics
import random

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

# Parametri ACO
alpha = 1.0
beta = 2.0
rho = 0.5  # Evaporazione iniziale
Q = 100.0

# Parametri avanzati
decay_min = 0.3
restart_threshold = 500
penalty_factor = 0.9

# Configurazione network - VARIABILE COMUNE
NETWORK_NAME = "network_160"
NETWORK_FILE = f"istanze/{NETWORK_NAME}.txt"


def somma_capacita_uscenti(G, nodo):
    """Calcola la somma delle capacità degli archi uscenti da un nodo"""
    return sum(G[u][v]["capacity"] for u, v in G.out_edges(nodo))


def somma_capacita_entranti(G, nodo):
    """Calcola la somma delle capacità degli archi entranti in un nodo"""
    return sum(G[u][v]["capacity"] for u, v in G.in_edges(nodo))


def calcola_flusso_massimo(G, sorgente, pozzo):
    """
    Calcola il flusso massimo teorico secondo la definizione della consegna.

    Args:
        G: Grafo NetworkX
        sorgente: Nodo sorgente
        pozzo: Nodo pozzo

    Returns:
        float: Flusso massimo teorico
    """
    # Somma capacità archi uscenti dalla sorgente
    capacita_uscenti_sorgente = somma_capacita_uscenti(G, sorgente)

    # Somma capacità archi entranti nel pozzo
    capacita_entranti_pozzo = somma_capacita_entranti(G, pozzo)

    # Il flusso massimo è limitato dal collo di bottiglia tra sorgente e pozzo
    flusso_massimo_teorico = min(capacita_uscenti_sorgente, capacita_entranti_pozzo)

    return flusso_massimo_teorico


def verifica_conservazione_flusso(flusso_archi, nodi_intermedi, sorgente, pozzo):
    """Verifica se il flusso rispetta la conservazione nei nodi intermedi"""
    violazioni = 0
    dettagli_violazioni = []

    for nodo in nodi_intermedi:
        if nodo == sorgente or nodo == pozzo:
            continue

        flusso_entrante = sum(
            flusso_archi.get((u, nodo), 0) for u, v in flusso_archi.keys() if v == nodo
        )
        flusso_uscente = sum(
            flusso_archi.get((nodo, v), 0) for u, v in flusso_archi.keys() if u == nodo
        )

        differenza = abs(flusso_entrante - flusso_uscente)
        if differenza > 1e-6:
            violazioni += 1
            dettagli_violazioni.append(
                {
                    "nodo": nodo,
                    "flusso_entrante": flusso_entrante,
                    "flusso_uscente": flusso_uscente,
                    "differenza": differenza,
                }
            )

    return violazioni == 0, dettagli_violazioni


def calcola_flusso_totale_dalla_sorgente(flusso_archi, sorgente):
    """Calcola il flusso totale che esce dalla sorgente"""
    return sum(
        flusso_archi.get((sorgente, v), 0)
        for u, v in flusso_archi.keys()
        if u == sorgente
    )


def calcola_flusso_totale_al_pozzo(flusso_archi, pozzo):
    """Calcola il flusso totale che entra nel pozzo"""
    return sum(
        flusso_archi.get((u, pozzo), 0) for u, v in flusso_archi.keys() if v == pozzo
    )


def aggiorna_parametri_dinamici(rho, miglioramenti_recenti, soluzioni_valide):
    """
    Aggiorna dinamicamente il tasso di evaporazione basandosi sulle prestazioni dell'algoritmo.

    Args:
        rho: Tasso di evaporazione corrente
        miglioramenti_recenti: Numero di miglioramenti nelle ultime iterazioni
        soluzioni_valide: Numero di soluzioni valide trovate

    Returns:
        float: Nuovo tasso di evaporazione
    """
    if miglioramenti_recenti == 0 or soluzioni_valide == 0:
        return max(decay_min, rho * 0.95)  # Riduci evaporazione se stagnazione
    return min(0.9, rho * 1.05)  # Aumenta evaporazione se miglioramenti


def penalizza_cammini_sfruttati(G, soglia=2.5):
    """
    Penalizza archi con concentrazioni eccessive di feromone per evitare convergenza prematura.

    Args:
        G: Grafo NetworkX
        soglia: Soglia di feromone oltre la quale applicare penalizzazione
    """
    for u, v in G.edges():
        if G[u][v]["pheromone"] > soglia:
            G[u][v]["pheromone"] *= penalty_factor


def reset_formiche(G, sorgente):
    """Resetta le formiche alla posizione iniziale"""
    return [sorgente for _ in range(len(list(G.out_edges(sorgente))))]


def reset_grafo(G_originale):
    """Resetta il grafo alle condizioni iniziali"""
    G = G_originale.copy()
    for u, v in G.edges():
        G[u][v]["capacity"] = G[u][v]["eta"]
        G[u][v]["pheromone"] = 1.0
    return G


def inizializzazione_grafo():
    """
    Inizializza il grafo leggendo da file di input.

    Returns:
        tuple: (grafo, sorgente, pozzo)
    """
    G = nx.DiGraph()

    with open(NETWORK_FILE) as file:
        nodi = int(file.readline())
        archi = int(file.readline())
        sorgente = int(file.readline())
        pozzo = int(file.readline())

        print(f"Sorgente: {sorgente}, Pozzo: {pozzo}")

        # Leggi tutti gli archi dal file
        for _ in range(archi):
            u, v, peso = file.readline().split()
            G.add_edge(
                int(u), int(v), capacity=float(peso), pheromone=1.0, eta=float(peso)
            )

    return G, sorgente, pozzo


def proportional_transition_rule(G, u, alpha=1.0, beta=2.0, visitati=None):
    """
    Regola di transizione proporzionale con controllo anti-ciclo.

    Args:
        G: Grafo NetworkX
        u: Nodo corrente
        alpha: Parametro di influenza feromone
        beta: Parametro di influenza euristica
        visitati: Set dei nodi già visitati

    Returns:
        list: Lista di dizionari con nodi e probabilità di transizione
    """
    vettore_prob = []
    vicini = list(G.successors(u))
    if visitati is None:
        visitati = set()

    # Filtra i vicini non visitati per evitare cicli
    vicini = [v for v in vicini if v not in visitati]
    if not vicini:
        return []

    # Calcola la somma per la normalizzazione
    somma = sum(
        (G[u][v]["pheromone"] ** alpha) * (G[u][v]["eta"] ** beta) for v in vicini
    )

    if somma == 0:
        return []

    # Calcola le probabilità di transizione
    for v in vicini:
        prob = (G[u][v]["pheromone"] ** alpha) * (G[u][v]["eta"] ** beta) / somma
        vettore_prob.append({"nodo_uscente": v, "probabilita": prob})

    return vettore_prob


def evaporazione_feromone(G, rho):
    """Applica l'evaporazione del feromone con limite minimo"""
    for u, v in G.edges():
        G[u][v]["pheromone"] *= 1 - rho
        G[u][v]["pheromone"] = max(G[u][v]["pheromone"], 0.01)


def rinforzo_locale(G, cammino, flusso_cammino, Q):
    """Applica rinforzo locale al cammino trovato"""
    for i in range(len(cammino) - 1):
        u, v = cammino[i], cammino[i + 1]
        capacita_originale = G[u][v]["eta"]
        if capacita_originale > 0:
            deposito = Q * (flusso_cammino / capacita_originale)
            G[u][v]["pheromone"] += deposito


def aggiornamento_globale_miglior_formica(G, miglior_cammino, miglior_flusso, Q):
    """Applica rinforzo aggiuntivo al miglior cammino trovato"""
    if miglior_cammino and miglior_flusso > 0:
        for i in range(len(miglior_cammino) - 1):
            u, v = miglior_cammino[i], miglior_cammino[i + 1]
            capacita_originale = G[u][v]["eta"]
            if capacita_originale > 0:
                deposito_extra = Q * (miglior_flusso / capacita_originale) * 0.5
                G[u][v]["pheromone"] += deposito_extra


def disegna_grafico_flusso_multi_run(
    tutti_flussi_iterazione, flusso_max_teorico, statistiche, valutazioni_lista
):
    """Disegna il grafico dei flussi per multiple esecuzioni - VERSIONE MODIFICATA"""

    # Configurazione figura con stile professionale
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor("white")

    # Palette colori professionale
    colori = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]

    # Trova quando ogni run raggiunge il flusso teorico
    iterazioni_teorico = []
    for flussi in tutti_flussi_iterazione:
        try:
            idx = next(
                i for i, f in enumerate(flussi) if abs(f - flusso_max_teorico) < 1e-6
            )
        except StopIteration:
            idx = None
        iterazioni_teorico.append(idx)

    # Trova il run migliore
    run_migliore = None
    iter_migliore = float("inf")
    for idx, iter_raggiunta in enumerate(iterazioni_teorico):
        if iter_raggiunta is not None and iter_raggiunta < iter_migliore:
            iter_migliore = iter_raggiunta
            run_migliore = idx

    # Plotta tutti i run
    for i, flussi in enumerate(tutti_flussi_iterazione):
        iterazioni = list(range(len(flussi)))
        is_best = i == run_migliore

        # Stile linea
        lw = 2.5 if is_best else 1.5
        alpha_val = 1.0 if is_best else 0.7
        col = "#000000" if is_best else colori[i % len(colori)]

        # Informazioni per la label
        iter_raggiunta = iterazioni_teorico[i]
        valutazioni_run = valutazioni_lista[i]

        if iter_raggiunta is not None:
            label = f"Esecuzione {i+1} ✓ (Convergenza: {iter_raggiunta} iter, Valutazioni: {valutazioni_run})"
        else:
            label = f"Esecuzione {i+1} ✗ (Valutazioni: {valutazioni_run})"

        if is_best:
            label = f"★ {label}"

        # Plotta la linea
        ax.plot(
            iterazioni,
            flussi,
            color=col,
            linewidth=lw,
            alpha=alpha_val,
            label=label,
            zorder=10 if is_best else 5,
        )

    # Linea del flusso teorico
    ax.axhline(
        y=flusso_max_teorico,
        color="#dc143c",
        linestyle="--",
        linewidth=2.5,
        label=f"Flusso Massimo Teorico: {flusso_max_teorico:.2f}",
        zorder=15,
        alpha=0.9,
    )

    # Personalizzazione assi
    ax.set_xlabel("Numero di Iterazioni", fontsize=13, fontweight="bold")
    ax.set_ylabel("Valore del Flusso Totale", fontsize=13, fontweight="bold")

    # Titolo dinamico con nome network
    network_display = NETWORK_NAME.replace("_", " ").title()
    ax.set_title(
        f"Analisi di Convergenza Algoritmo ACO - Istanza {network_display}\nConfronto tra Multiple Esecuzioni Indipendenti",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )

    # Griglia più sottile
    ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)

    # Legenda migliorata - posizionata in alto a destra
    legend = ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=9,
        frameon=True,
        fancybox=True,
        shadow=True,
    )
    legend.get_frame().set_facecolor("#f8f9fa")
    legend.get_frame().set_alpha(0.95)

    # Rimuovi spines superiori e destri
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # Colore di sfondo
    ax.set_facecolor("#fafbfc")

    # Tick personalizzati
    ax.tick_params(
        axis="both", which="major", labelsize=11, direction="out", length=4, width=0.8
    )

    # Box informativo con statistiche
    stats_text = (
        f"Esecuzioni Riuscite: {int(statistiche['success_rate'] * 10)}/10\n"
        f"Flusso Medio: {statistiche['mean']:.1f}\n"
        f"Deviazione Standard: {statistiche['std_dev']:.1f}\n"
        f"Convergenza Media: {statistiche['avg_convergence']:.0f} iter\n"
        f"Valutazioni Medie: {statistiche['avg_evaluations']:.0f}"
    )

    # Posiziona il box delle statistiche in basso a destra
    ax.text(
        0.98,
        0.02,
        stats_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=dict(
            boxstyle="round,pad=0.8",
            facecolor="#ffffff",
            alpha=0.95,
            edgecolor="#cccccc",
            linewidth=1.2,
        ),
    )

    # Layout ottimizzato
    plt.tight_layout()

    # Mostra il grafico
    plt.show()


def ACO_avanzato_integrato(
    G, sorgente, pozzo, flusso_teorico, iter_max=20000, verbose=False
):
    """Algoritmo ACO avanzato con verifica di conservazione del flusso integrata"""
    miglioramento_counter = 0
    rho_dinamico = rho
    miglior_flusso_globale = 0
    miglior_cammino_globale = []
    flusso_totale = 0.0
    flussi_per_iterazione = []

    valutazioni_funzione_obiettivo = 0

    # Tracking per miglioramenti
    miglioramenti_recenti = 0

    # Tracking per conservazione flusso
    flusso_archi = {}
    nodi_intermedi = set(G.nodes()) - {sorgente, pozzo}

    # Statistiche per la conservazione del flusso
    controlli_conservazione = 0
    violazioni_totali = 0
    violazioni_per_iterazione = []

    if verbose:
        print(
            "Inizio algoritmo ACO avanzato integrato con verifica conservazione flusso..."
        )

    for iterazione in range(1, iter_max + 1):
        formiche = reset_formiche(G, sorgente)
        soluzioni_valide = 0
        cammini_validi = []
        miglior_flusso_iterazione = 0
        miglior_cammino_iterazione = []

        # Esecuzione delle formiche
        for formica in formiche:
            u = formica
            cammino = [u]
            visitati = {u}
            flussi = []

            # Costruzione del cammino
            while u != pozzo:
                vettore = proportional_transition_rule(G, u, alpha, beta, visitati)
                if not vettore:
                    break

                # Selezione del prossimo nodo
                nodi = [x["nodo_uscente"] for x in vettore]
                prob = [x["probabilita"] for x in vettore]

                # Normalizzazione delle probabilità
                prob = np.array(prob)
                if prob.sum() > 0:
                    prob = prob / prob.sum()
                    prossimo = np.random.choice(nodi, p=prob)
                else:
                    break

                flussi.append(G[u][prossimo]["capacity"])
                cammino.append(prossimo)
                visitati.add(prossimo)
                u = prossimo

            # Verifica se il cammino è valido
            if u == pozzo and flussi:
                soluzioni_valide += 1
                flusso_cammino = min(flussi)

                # *** VALUTAZIONE FUNZIONE OBIETTIVO ***
                # Conta solo quando si trova un cammino valido (come nell'originale)
                valutazioni_funzione_obiettivo += 1

                flusso_totale += flusso_cammino

                # Aggiorna tracking degli archi
                for i in range(len(cammino) - 1):
                    arco = (cammino[i], cammino[i + 1])
                    flusso_archi[arco] = flusso_archi.get(arco, 0) + flusso_cammino

                # Salva il cammino per il rinforzo
                cammini_validi.append(
                    {"cammino": cammino.copy(), "flusso": flusso_cammino}
                )

                # Aggiorna il miglior cammino dell'iterazione
                if flusso_cammino > miglior_flusso_iterazione:
                    miglior_flusso_iterazione = flusso_cammino
                    miglior_cammino_iterazione = cammino.copy()

                # Aggiorna il miglior cammino globale
                if flusso_cammino > miglior_flusso_globale:
                    miglior_flusso_globale = flusso_cammino
                    miglior_cammino_globale = cammino.copy()
                    miglioramento_counter = 0
                    miglioramenti_recenti += 1
                else:
                    miglioramento_counter += 1

                # Aggiorna le capacità degli archi
                for i in range(len(cammino) - 1):
                    a, b = cammino[i], cammino[i + 1]
                    G[a][b]["capacity"] -= flusso_cammino
                    G[a][b]["capacity"] = max(0.0, G[a][b]["capacity"])

        # *** VERIFICA CONSERVAZIONE DEL FLUSSO ***
        if iterazione % 100 == 0 and flusso_archi:  # Controlla ogni 100 iterazioni
            controlli_conservazione += 1
            conservazione_ok, dettagli_violazioni = verifica_conservazione_flusso(
                flusso_archi, nodi_intermedi, sorgente, pozzo
            )

            num_violazioni = len(dettagli_violazioni)
            violazioni_totali += num_violazioni
            violazioni_per_iterazione.append(num_violazioni)

            if not conservazione_ok and verbose:
                print(
                    f"ATTENZIONE: Violazioni conservazione flusso all'iterazione {iterazione}:"
                )
                for violazione in dettagli_violazioni[:3]:  # Mostra solo le prime 3
                    print(
                        f"  Nodo {violazione['nodo']}: entrata={violazione['flusso_entrante']:.2f}, "
                        f"uscita={violazione['flusso_uscente']:.2f}, diff={violazione['differenza']:.4f}"
                    )
                if len(dettagli_violazioni) > 3:
                    print(f"  ... e altre {len(dettagli_violazioni) - 3} violazioni")

            # Verifica coerenza flusso sorgente-pozzo
            flusso_sorgente = calcola_flusso_totale_dalla_sorgente(
                flusso_archi, sorgente
            )
            flusso_pozzo = calcola_flusso_totale_al_pozzo(flusso_archi, pozzo)

            if abs(flusso_sorgente - flusso_pozzo) > 1e-6 and verbose:
                print(
                    f"ATTENZIONE: Incoerenza flusso sorgente-pozzo all'iterazione {iterazione}:"
                )
                print(f"  Flusso dalla sorgente: {flusso_sorgente:.2f}")
                print(f"  Flusso al pozzo: {flusso_pozzo:.2f}")
                print(f"  Differenza: {abs(flusso_sorgente - flusso_pozzo):.4f}")

        # Fase di aggiornamento feromone
        evaporazione_feromone(G, rho_dinamico)

        # Rinforzo locale per tutti i cammini validi
        for cammino_info in cammini_validi:
            rinforzo_locale(G, cammino_info["cammino"], cammino_info["flusso"], Q)

        # Rinforzo globale per il miglior cammino dell'iterazione
        if miglior_cammino_iterazione:
            aggiornamento_globale_miglior_formica(
                G, miglior_cammino_iterazione, miglior_flusso_iterazione, Q
            )

        # Penalizzazione dei cammini sfruttati
        penalizza_cammini_sfruttati(G)

        # Aggiornamento dinamico dei parametri
        rho_dinamico = aggiorna_parametri_dinamici(
            rho_dinamico, miglioramenti_recenti, soluzioni_valide
        )

        # Reset del counter dei miglioramenti
        if iterazione % 100 == 0:
            miglioramenti_recenti = 0

        # Tracking del flusso
        flussi_per_iterazione.append(flusso_totale)

        if verbose and iterazione % 1000 == 0:
            print(
                f"Iterazione {iterazione}: flusso totale = {flusso_totale:.2f}, "
                f"rho = {rho_dinamico:.3f}, soluzioni valide = {soluzioni_valide}, "
                f"controlli conservazione = {controlli_conservazione}, "
                f"violazioni totali = {violazioni_totali}"
            )

        # *** CONDIZIONE DI TERMINAZIONE PER OTTIMALITÀ ***
        if abs(flusso_totale - flusso_teorico) < 1e-6:
            if verbose:
                print(
                    f"OTTIMALITÀ RAGGIUNTA: Flusso massimo teorico {flusso_teorico:.2f} "
                    f"raggiunto alla iterazione {iterazione}!"
                )
                print(f"Flusso ottenuto: {flusso_totale:.2f}")
            break

        # Restart se nessun miglioramento
        if miglioramento_counter > restart_threshold:
            if verbose:
                print(f"Restart alla iterazione {iterazione}")
            for u, v in G.edges():
                G[u][v]["pheromone"] = 1.0
            miglioramento_counter = 0
            miglioramenti_recenti = 0

        # Verifica se ci sono ancora formiche attive
        if soluzioni_valide == 0:
            if verbose:
                print("Nessuna formica ha trovato un cammino valido. Arresto.")
            break

    # Statistiche finali sulla conservazione
    stats_conservazione = {
        "controlli_totali": controlli_conservazione,
        "violazioni_totali": violazioni_totali,
        "violazioni_per_iterazione": violazioni_per_iterazione,
        "media_violazioni": violazioni_totali / max(1, controlli_conservazione),
    }

    return (
        flusso_totale,
        flussi_per_iterazione,
        valutazioni_funzione_obiettivo,  # Conta le valutazioni della funzione obiettivo
        miglior_cammino_globale,
        stats_conservazione,
    )


def esegui_esperimento_completo(
    grafo_originale, sorgente, pozzo, flusso_max_teorico, runs=10, iter_max=20000
):
    """
    Esegue un esperimento completo con multiple esecuzioni indipendenti.

    Args:
        grafo_originale: Grafo NetworkX originale
        sorgente: Nodo sorgente
        pozzo: Nodo pozzo
        flusso_max_teorico: Flusso massimo teorico
        runs: Numero di esecuzioni indipendenti
        iter_max: Numero massimo di iterazioni

    Returns:
        dict: Statistiche complete dell'esperimento
    """
    # Inizializzazione strutture dati
    flussi_massimi = []
    valutazioni_funzione_totali = []
    tutti_flussi_iterazione = []
    tempi_convergenza = []
    statistiche_conservazione = []

    # Semi deterministici per riproducibilità
    semi = [42, 123, 456, 789, 101112, 131415, 161718, 192021, 222324, 252627]

    # Esecuzione dei run indipendenti
    for run in range(runs):
        # Imposta il seed per riproducibilità
        np.random.seed(semi[run])
        random.seed(semi[run])

        # Reset del grafo alle condizioni iniziali
        G = reset_grafo(grafo_originale)

        # Esecuzione dell'algoritmo ACO
        (
            flusso_finale,
            flussi_iterazione,
            valutazioni_obj,
            miglior_cammino,
            stats_conservazione,
        ) = ACO_avanzato_integrato(
            G, sorgente, pozzo, flusso_max_teorico, iter_max, verbose=False
        )

        # Salva i risultati del run
        flussi_massimi.append(flusso_finale)
        valutazioni_funzione_totali.append(valutazioni_obj)
        tutti_flussi_iterazione.append(flussi_iterazione)
        statistiche_conservazione.append(stats_conservazione)

        # Calcola quando raggiunge il flusso teorico
        try:
            tempo_convergenza = next(
                i
                for i, f in enumerate(flussi_iterazione)
                if abs(f - flusso_max_teorico) < 1e-6
            )
        except StopIteration:
            tempo_convergenza = len(flussi_iterazione)

        tempi_convergenza.append(tempo_convergenza)

        # Print risultati del run
        print(
            f"Run {run + 1}: Flusso = {flusso_finale:.1f}, Convergenza = {tempo_convergenza} iter, Valutazioni = {valutazioni_obj}"
        )

    # Calcola statistiche finali
    best = max(flussi_massimi)
    mean = statistics.mean(flussi_massimi)
    std_dev = statistics.stdev(flussi_massimi) if len(flussi_massimi) > 1 else 0
    avg_evaluations = statistics.mean(valutazioni_funzione_totali)
    avg_convergence = statistics.mean(tempi_convergenza)

    # Statistiche conservazione
    avg_conservation_checks = statistics.mean(
        [s["controlli_totali"] for s in statistiche_conservazione]
    )
    avg_violations = statistics.mean(
        [s["violazioni_totali"] for s in statistiche_conservazione]
    )

    # Conta quanti run hanno raggiunto l'ottimo
    ottimi_raggiunti = sum(
        1 for f in flussi_massimi if abs(f - flusso_max_teorico) < 1e-6
    )

    # Crea dizionario statistiche
    statistiche = {
        "best": best,
        "mean": mean,
        "std_dev": std_dev,
        "avg_evaluations": avg_evaluations,
        "avg_convergence": avg_convergence,
        "success_rate": ottimi_raggiunti / runs,
        "avg_conservation_checks": avg_conservation_checks,
        "avg_violations": avg_violations,
    }

    # Print risultati finali (5 valori principali)
    print(f"\nRisultati finali:")
    print(f"(1) Best: {best:.1f}")
    print(f"(2) Mean: {mean:.1f}")
    print(f"(3) Standard Deviation: {std_dev:.1f}")
    print(f"(4) Iterazioni medie: {avg_convergence:.0f}")
    print(f"(5) Valutazioni medie: {avg_evaluations:.0f}")

    # Genera grafico di convergenza
    disegna_grafico_flusso_multi_run(
        tutti_flussi_iterazione,
        flusso_max_teorico,
        statistiche,
        valutazioni_funzione_totali,
    )

    return statistiche


if __name__ == "__main__":
    # Inizializzazione del grafo e parametri
    grafo_originale, sorgente, pozzo = inizializzazione_grafo()
    flusso_massimo = calcola_flusso_massimo(grafo_originale, sorgente, pozzo)

    # Esecuzione esperimento secondo protocollo della consegna
    statistiche_finali = esegui_esperimento_completo(
        grafo_originale, sorgente, pozzo, flusso_massimo, runs=10, iter_max=20000
    )
