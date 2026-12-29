# I guasti

[English](FAULTS.md) · Italiano

Leggere prima questa pagina rovina l'esercizio. Torna qui quando `check.py` mantiene tutte le promesse, o dopo un'ora in cui non vai avanti.

<details>
<summary>Mostra i guasti</summary>

1. **Le frodi si conoscono troppo presto.** Nel training, la feature "frodi negli ultimi 14 giorni" conta anche quelle che nessuno aveva ancora scoperto, compreso il pagamento stesso. Il modello impara a fidarsi di un'informazione che dal vivo non esiste.
2. **Il futuro nella spesa abituale.** La media di ogni cliente nel training usa tutta la storia, anche i pagamenti successivi. Il servizio, giustamente, solo quelli passati.
3. **Centesimi ed euro.** Il servizio calcola il logaritmo dei centesimi, il training quello degli euro. Il cento per cento dei pagamenti ha feature diverse. La cura per i primi tre guasti è una sola: **un unico codice** per i due usi, che riproduce gli eventi in ordine.
4. **Uno split a caso.** Con dati nel tempo, il test deve venire dopo il training.
5. **Soglia 0,5.** Bloccare un cliente onesto costa 6 euro, lasciar passare una frode molto di più. La soglia si sceglie su quei numeri, in un periodo che il modello non ha visto.
6. **La storia riletta ogni volta.** Per ogni pagamento si scorrono tutti quelli mai arrivati. Bastano tre numeri per cliente.
7. **Il modello ricaricato a ogni decisione.** Qui è piccolo e quasi non si nota nelle misure. Con un modello da 200 MB sarebbe il problema principale: si rilegge solo quando cambia.
8. **Il riferimento che si muove.** Il monitor confronta ogni settimana con quella prima. Un cambiamento lento non si vede mai.
9. **Sì e no in una scatola sola.** `distance` divide i valori in intervalli usando i quantili. Con una feature che vale solo 0 o 1 ne esce uno solo, e la distanza è sempre zero.
10. **Nessun esame prima di pubblicare.** Qualunque modello va online, anche uno addestrato su dati rovinati.
11. **Scrivere sopra il modello in uso.** Se il salvataggio si interrompe a metà, il servizio non parte più. Si scrive un file nuovo e si scambia in un colpo solo.
12. **Nessun ritorno indietro.** Il modello precedente va conservato, e tornare a quello deve essere un comando.

</details>
