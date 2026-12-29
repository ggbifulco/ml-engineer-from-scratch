[ML Engineer from scratch](../../README.it.md)

# Modulo 3: Valutare bene un modello

*Livello: Fondamenta.* Split, metriche, calibrazione, anomalie e spiegazioni: è qui che si vede la differenza tra un principiante e un professionista.

[English](README.md) · Italiano

## Lezioni

- **16. [Dividere i dati ed evitare il leakage](16-data-splits-leakage/README.it.md)** (140 min): Un modello può prendere 100% nei tuoi test e fallire il primo giorno di lavoro. Impari a dividere i dati in modo onesto e a scovare le informazioni che non dovevano esserci.
- **17. [Precision, recall e le altre metriche](17-classification-metrics/README.it.md)** (140 min): Un modello con il 98% di accuracy può essere inutile. Impari a leggere i quattro esiti possibili, a scegliere la metrica giusta per il problema e a scoprire i gruppi che la media nasconde.
- **18. [Classi rare e probabilità calibrate](18-calibration-imbalance/README.it.md)** (140 min): Se il modello dice 30%, succede davvero 30 volte su 100? Impari a controllarlo, a capire perché bilanciare le classi rovina le probabilità e a correggerle in tre modi.
- **19. [Feature engineering: dare al modello le domande giuste](19-feature-engineering/README.it.md)** (145 min): "200 euro" dice poco, "dieci volte la spesa abituale" dice quasi tutto. Impari a costruire feature che aiutano davvero: rapporti, date, categorie, medie nel tempo e valori mancanti.
- **20. [Serie temporali: prevedere i prossimi giorni](20-time-series/README.it.md)** (150 min): Quante pagnotte infornare la settimana prossima? Scomponi le vendite, costruisci un modello che batte la regola ingenua e trasformi la previsione in una decisione, con il suo margine di errore.
- **21. [Anomaly detection: trovare quello che non dovrebbe esserci](21-anomaly-detection/README.it.md)** (160 min): Una pompa si rompe due volte l'anno, quindi di guasti da mostrare a un modello quasi non ce ne sono. Impari a riconoscere lo strano conoscendo bene il normale: soglie robuste, Mahalanobis, isolation forest, LOF e autoencoder, tutti alla prova sugli stessi quattro guasti.
- **22. [Spiegare un modello: valori di Shapley, equità e regole](22-explainability-fairness/README.it.md)** (140 min): Una banca dice no a Marco e Marco chiede perché. Costruisci da zero i valori di Shapley, trovi che cosa cambierebbe la risposta e controlli se il modello tratta allo stesso modo gruppi diversi.

## Progetto: Verificare il modello di qualcun altro

Scegli un notebook pubblico molto votato, controlla se i risultati reggono e pubblica la tua analisi, con rispetto per chi l'ha scritto.

Circa 12 ore. **Hai finito quando:**

- [ ] Hai riprodotto il punteggio originale e l'hai ricalcolato con uno split corretto
- [ ] Ogni numero ha il suo intervallo di confidenza
- [ ] Hai dimostrato almeno un miglioramento
