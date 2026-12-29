[ML Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Progetto finale: un antifrode da salvare

[English](README.md) · Italiano &nbsp;|&nbsp; Circa 24 ore

Una società di carte di credito blocca i pagamenti sospetti con un modello. Chi l'ha costruito prometteva grandi risultati, poi è passato a un altro team. Da quando il sistema è online:

- il modello è meno bravo di quanto diceva il training, e nessuno sa perché;
- si perdono ancora migliaia di euro in frodi, ma la dashboard dice "accuracy 96%";
- d'estate i clienti hanno cominciato a viaggiare, e il monitoraggio non ha mai suonato;
- un venerdì è stato pubblicato un modello addestrato su dati rovinati, e nessuno sapeva come tornare a quello di prima;
- più pagamenti arrivano, più il servizio è lento.

| File | Che cosa contiene |
|---|---|
| `system/features.py` | Le feature, calcolate due volte: per il training e per il servizio |
| `system/train.py` | Training, soglia, qualità promessa |
| `system/service.py` | La decisione su un pagamento |
| `system/monitor.py` | L'allarme quando i dati cambiano |
| `system/release.py` | Come si pubblica un modello nuovo |
| `system/world.py` | Undici mesi di pagamenti simulati. **Non si tocca** |
| `check.py` | Riproduce i pagamenti nell'ordine giusto e misura le promesse. Dura meno di un minuto |

Un dettaglio che conta: di una frode si viene a sapere **da 5 a 30 giorni dopo**, quando il cliente telefona. È il campo `known_day`.

## Parti dalle misure

```bash
cd stages/11-towards-a-senior-role/project
python check.py
```

Ogni riga è una promessa fatta a chi usa il sistema: quanto è stato misurato, e quanto era stato promesso. Molte dicono FAIL. Alla fine non deve dirlo nessuna.

I tempi dipendono dal tuo computer. Se è molto più lento di un normale portatile puoi allargare quelli in secondi, spiegando il perché nel tuo documento. Gli altri restano così.

## Che cosa fare

1. **Leggi, poi scommetti.** Prima di eseguire qualcosa, scrivi quali guasti vedi nel codice e che cosa dovrebbe provocare ognuno. Scoprirai quanto è allenato il tuo occhio.
2. **Misura.** Collega ogni FAIL a una causa. Se non ci riesci, aggiungi una misura tua: `check.py` vede solo quello che esce.
3. **Un guasto alla volta.** Per ognuno: la misura prima, la correzione più piccola, la misura dopo, un commit. Se cambi tutto insieme, non saprai mai che cosa serviva.
4. **Aggiungi un test per ogni guasto**, così non ritorna.
5. **Scrivi il documento**, partendo da [DESIGN.it.md](DESIGN.it.md). Due pagine, non di più.
6. **Difendilo.** Dallo a una persona del mestiere e fatti fare le domande qui sotto. Se non hai nessuno, registrati mentre rispondi ad alta voce.

## Le domande che ti faranno

- La persona responsabile del prodotto vuole fermare il 99% delle frodi. Quanto costa, e chi paga?
- Come dimostri che nessuna feature usa informazioni arrivate dopo? Reggerebbe anche per una feature che aggiungerà qualcun altro tra sei mesi?
- L'allarme suona di sabato notte. Che cosa deve fare chi risponde, nei primi quindici minuti?
- Un modello nuovo costa meno in media, ma blocca molto di più i clienti che viaggiano. Lo pubblichi?

## Quando hai finito

[FAULTS.it.md](FAULTS.it.md) elenca i guasti uno per uno, e in `solution/` c'è una versione riparata, da provare con `python check.py --solution`. È una soluzione, non l'unica: se la tua è diversa e mantiene le promesse, spiega perché è migliore.

**Hai finito quando:**

- [ ] Tutte le promesse di check.py sono mantenute, tre volte di fila
- [ ] Per ogni guasto hai scritto come l'hai trovato, la misura prima e la misura dopo
- [ ] Un documento di due pagine spiega le scelte, le alternative scartate e quando non basteranno più
- [ ] Hai difeso il documento davanti a una persona del mestiere, e hai annotato che cosa ti ha fatto cambiare
