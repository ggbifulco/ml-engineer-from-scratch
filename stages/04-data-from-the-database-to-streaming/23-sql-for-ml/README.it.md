[ML Engineer from scratch](../../../README.it.md) / [I dati, dal database allo streaming](../README.it.md)

# SQL per il machine learning

I dati di un'azienda stanno in un database, non in un file CSV. Impari a unire tabelle senza gonfiare i numeri, a usare le window function e a costruire una tabella di training che non bara sul tempo.

[English](README.md) · Italiano &nbsp;|&nbsp; 140 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/ml-engineer-from-scratch/blob/main/stages/04-data-from-the-database-to-streaming/23-sql-for-ml/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/ml-engineer/sql-for-ml)

## A cosa serve

Nei corsi i dati arrivano in un file: lo apri e sono già lì, una riga per esempio e una colonna per feature. Il primo giorno di lavoro il file non c'è. C'è un **database** con 200 tabelle, e quella che ti serve non esiste ancora. La devi costruire tu.

Prendiamo un negozio online. Vuoi prevedere quali clienti compreranno di nuovo entro 30 giorni. I clienti stanno in una tabella, gli ordini in un'altra, i messaggi all'assistenza in una terza. Il modello invece vuole **una riga per cliente**, con dentro tutto.

La lingua per chiederlo si chiama **SQL** (*Structured Query Language*). Ha cinquant'anni, e quasi ogni azienda ci tiene i dati. Una richiesta scritta in SQL si chiama **query**.

Scrivere una query che funziona è facile. Il guaio è che anche una query sbagliata funziona: restituisce una tabella ordinata, con i numeri sbagliati. In questa lezione impari a:

- unire più tabelle senza perdere clienti e senza contare due volte gli stessi soldi;
- gestire i valori mancanti, che in SQL si comportano in modo strano;
- calcolare feature come "giorni dall'ordine precedente";
- costruire una tabella di training in cui il modello non vede il futuro;
- capire perché una query è lenta.

## Come funziona

### Tabelle che si parlano

Un database è un insieme di **tabelle**. Ognuna parla di una cosa sola: i clienti, gli ordini, i ticket. Le righe sono i casi, le colonne le informazioni.

![Due tabelle collegate dal codice del cliente](figures/tables.it.svg)

*Il cliente 2 è scritto una volta sola a sinistra. I suoi tre ordini lo citano con il codice.*

Due parole che sentirai sempre:

- la **chiave primaria** identifica una riga: non esistono due clienti con lo stesso `id`;
- una **chiave esterna** è il codice di una riga che sta altrove: `customer_id` in `orders` dice di chi è l'ordine.

Perché non mettere tutto in una tabella sola? Perché la città di un cliente con 50 ordini sarebbe scritta 50 volte. Al primo trasloco dovresti correggerle tutte, e prima o poi ne dimenticheresti una.

### Una query si legge in un ordine diverso

Questa query chiede la spesa media per città:

> `SELECT` città, media dell'importo `FROM` ordini `WHERE` data da giugno `GROUP BY` città

Si scrive cominciando da `SELECT`, ma il database la esegue in un altro ordine:

![L'ordine in cui lavora il database](figures/order.it.svg)

*SELECT, che scrivi per primo, è quasi l'ultimo a essere eseguito.*

Sapere questo spiega molti errori. `WHERE` lavora prima dei gruppi, quindi non può contenere un conteggio: per scartare i gruppi piccoli c'è `HAVING`. E in molti database un nome inventato in `SELECT` non esiste ancora quando viene eseguito `WHERE`.

### Unire: chi resta e chi sparisce

`JOIN` abbina le righe di due tabelle che hanno la stessa chiave. Chi non trova un abbinamento viene **scartato**. `LEFT JOIN` invece tiene tutte le righe della tabella di sinistra, e dove manca l'abbinamento scrive `NULL`, cioè "vuoto".

![JOIN e LEFT JOIN a confronto](figures/joins.it.svg)

*Carla si è registrata e non ha mai comprato. Per un modello è un esempio prezioso.*

Per il machine learning la differenza è enorme. Se la tabella di training viene da un `JOIN` con gli ordini, i clienti che non hanno mai comprato non ci sono. Il modello non li vedrà mai, e in produzione arriveranno.

### Unire: quando le righe si moltiplicano

C'è un secondo rischio, meno noto. Se la stessa chiave compare più volte in **tutte e due** le tabelle, ogni riga di una si abbina a ogni riga dell'altra:

$$
\text{righe} = \sum_{k} n_k \cdot m_k
$$

$k$ scorre i clienti, $n_k$ è il numero di ordini del cliente $k$ e $m_k$ il numero dei suoi ticket. Il simbolo $\sum_k$ dice di sommare su tutti i clienti.

![Tre ordini e due ticket diventano sei righe](figures/fanout.it.svg)

*Il cliente ha speso 60 euro. Dopo l'unione la somma dice 120.*

Si chiama **fan-out**, "apertura a ventaglio". Non dà errori e non dà avvisi. Il rimedio: prima riassumi ogni tabella a **una riga per cliente**, poi unisci. Ogni $m_k$ diventa al massimo 1, e niente si moltiplica.

### NULL vuol dire "non lo so"

`NULL` non è zero e non è un testo vuoto. È un valore sconosciuto, e SQL lo prende alla lettera. "La città sconosciuta è diversa da Milano?" La risposta onesta è "non lo so". `WHERE` tiene solo le righe in cui la risposta è sì.

| Espressione | Risultato |
|---|---|
| `NULL = NULL` | sconosciuto |
| `NULL <> 'Milano'` | sconosciuto |
| `city IS NULL` | vero o falso, sempre |
| `COUNT(*)` | conta tutte le righe |
| `COUNT(city)` | conta solo le righe in cui `city` non è vuota |
| `AVG(amount)` | ignora i vuoti, non li considera zero |

L'ultima riga ha conseguenze per le feature. Con tre importi, 10, 20 e uno mancante:

$$
\text{AVG} = \frac{10 + 20}{2} = 15 \qquad \text{e non} \qquad \frac{10 + 20 + 0}{3} = 10
$$

Se per te "manca" vuol dire "zero", devi scriverlo tu con `COALESCE(amount, 0)`, che restituisce il primo valore non vuoto.

### Guardare le righe vicine

`GROUP BY` comprime: tanti ordini diventano una riga. A volte però vuoi tenere ogni ordine e aggiungergli un'informazione che dipende dagli altri: che numero d'ordine è, quanto ha speso il cliente fino a quel momento, quanti giorni sono passati dal precedente. Servono le **window function**, le funzioni a finestra.

![GROUP BY e una window function a confronto](figures/windows.it.svg)

*A destra le righe restano cinque. La colonna verde è un totale progressivo, che riparte per ogni cliente.*

Si riconoscono da `OVER (...)`. Dentro ci sono due istruzioni: `PARTITION BY` dice quali righe stanno nello stesso gruppo, `ORDER BY` in che ordine guardarle.

### Il momento della previsione

Una tabella di training per un problema che riguarda il futuro ha bisogno di una data che separa due mondi. Si chiama **cutoff**, il "taglio", e la indico con $t_0$:

$$
\underbrace{x_i = f(\text{eventi con } t < t_0)}_{\text{feature}} \qquad\qquad \underbrace{y_i = 1 \;\text{ se esiste un ordine con } t_0 \le t < t_0 + 30}_{\text{risposta}}
$$

In parole: le feature $x_i$ del cliente $i$ usano solo eventi **precedenti** al taglio. La risposta $y_i$ vale 1 se nei 30 giorni successivi c'è almeno un ordine.

![Le feature prima del taglio, la risposta dopo](figures/cutoff.it.svg)

*È la stessa regola della lezione sul leakage, scritta con due condizioni sulle date.*

### Perché una query è lenta

Senza aiuti, per trovare gli ordini del cliente 6 il database legge **tutte** le righe. Con 10 milioni di ordini, sono 10 milioni di letture. Un **indice** è un elenco ordinato, come l'indice analitico in fondo a un libro. In un elenco ordinato si cerca dimezzando ogni volta:

$$
\text{confronti} \approx \log_2 n
$$

$\log_2 n$ è il numero di volte in cui puoi dividere $n$ a metà prima di arrivare a 1. Per un miliardo di righe fa circa 30.

![Righe da guardare con e senza indice](figures/index.it.svg)

*Sull'asse verticale ogni linea vale mille volte quella sotto.*

L'indice non è gratis: occupa spazio e va aggiornato a ogni scrittura. Si mette sulle colonne usate per cercare e per unire, non su tutte.

## Scriviamo il codice

Usiamo **SQLite**, un database completo che è già dentro Python. La sintassi è quasi la stessa di PostgreSQL, MySQL, BigQuery e Snowflake.

### Passo 1: un negozio dentro un database

`make_shop` inventa un anno di vita di un negozio: 3.000 clienti che si registrano in giorni diversi, comprano con frequenze diverse e a un certo punto spariscono. `CREATE TABLE` crea una tabella vuota, `INSERT` ci scrive le righe.

```python
import sqlite3
import numpy as np, pandas as pd

def make_shop(n=3000, seed=0):                              # an online shop, one year of life
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", periods=365)
    city = rng.choice(["Milano", "Roma", "Napoli", None], n, p=[.4, .3, .2, .1])
    joined, rate, quits = rng.integers(0, 270, n), rng.gamma(2, .012, n), rng.exponential(260, n)
    orders, tickets = [], []
    for c in range(n):
        last = min(joined[c] + quits[c], 365)                # after this day the customer is gone
        for day in np.flatnonzero(rng.random(365) < rate[c]):
            if joined[c] <= day < last:
                orders.append((c + 1, days[day].strftime("%Y-%m-%d"), round(rng.gamma(4, 12), 2)))
        for day in np.flatnonzero(rng.random(365) < .004):
            if joined[c] <= day < last:
                tickets.append((c + 1, days[day].strftime("%Y-%m-%d")))
    customers = [(c + 1, city[c], days[joined[c]].strftime("%Y-%m-%d")) for c in range(n)]
    return customers, orders, tickets

customers, orders, tickets = make_shop()
db = sqlite3.connect(":memory:")                            # a whole database, in memory
db.executescript("""
CREATE TABLE customers (id INTEGER PRIMARY KEY, city TEXT, joined TEXT);
CREATE TABLE orders    (id INTEGER PRIMARY KEY, customer_id INTEGER, day TEXT, amount REAL);
CREATE TABLE tickets   (id INTEGER PRIMARY KEY, customer_id INTEGER, day TEXT);
""")
db.executemany("INSERT INTO customers VALUES (?, ?, ?)", customers)
db.executemany("INSERT INTO orders (customer_id, day, amount) VALUES (?, ?, ?)", orders)
db.executemany("INSERT INTO tickets (customer_id, day) VALUES (?, ?)", tickets)

def ask(query, *values):                                    # runs a query, gives back a table
    return pd.read_sql_query(query, db, params=values)

print(ask("SELECT * FROM customers LIMIT 3").to_string(index=False))
print(ask("SELECT * FROM orders ORDER BY day LIMIT 3").to_string(index=False))
```
```text
 id   city     joined
  1   Roma 2025-08-28
  2 Milano 2025-02-14
  3 Milano 2025-05-25
  id  customer_id        day  amount
3836         1077 2025-01-02   30.28
4287         1221 2025-01-03   32.18
1012          312 2025-01-04   39.77
```

`SELECT *` vuol dire "tutte le colonne", `LIMIT 3` "fermati a tre righe". Da qui in poi la funzione `ask` manda una query al database e riceve una tabella di pandas.

Le date sono testi nel formato anno-mese-giorno. Scritte così, l'ordine alfabetico coincide con quello del calendario, quindi `<` e `>=` funzionano.

### Passo 2: filtrare e raggruppare

`AS` dà un nome più corto, o un nome nuovo. `o` è la tabella degli ordini, `c` quella dei clienti.

```python
print(ask("""
SELECT c.city, COUNT(*) AS orders, ROUND(AVG(o.amount), 2) AS average
FROM orders AS o
JOIN customers AS c ON c.id = o.customer_id
WHERE o.day >= '2025-06-01'
GROUP BY c.city
HAVING COUNT(*) > 500
ORDER BY orders DESC
""").to_string(index=False))
```
```text
  city  orders  average
Milano    3321    48.02
  Roma    2246    47.51
Napoli    1615    47.33
   NaN     728    47.64
```

Leggila nell'ordine del database: unisci ordini e clienti, tieni solo gli ordini da giugno in poi, forma un gruppo per città, scarta i gruppi con 500 ordini o meno, calcola conteggio e media, ordina dal più grande.

`NaN` è il modo in cui pandas mostra un `NULL`: 728 ordini vengono da clienti di cui non sappiamo la città. `GROUP BY` li mette tutti in un gruppo loro.

### Passo 3: i clienti spariti

Contiamo quanti clienti restano dopo i due tipi di unione.

```python
inner = ask("SELECT c.id FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id")
left = ask("""
SELECT c.id, COUNT(o.id) AS n_orders
FROM customers c LEFT JOIN orders o ON o.customer_id = c.id
GROUP BY c.id
""")
print("customers:", len(customers))
print("after JOIN:     ", len(inner))
print("after LEFT JOIN:", len(left), "of which with 0 orders:", (left["n_orders"] == 0).sum())
```
```text
customers: 3000
after JOIN:      2323
after LEFT JOIN: 3000 of which with 0 orders: 677
```

Con `JOIN` spariscono 677 clienti su 3.000, più di uno su cinque. Sono tutti clienti che **non hanno mai comprato**, quindi proprio quelli su cui la risposta è più spesso "no". Un modello addestrato senza di loro sarebbe troppo ottimista.

Nota `COUNT(o.id)` e non `COUNT(*)`. Un cliente senza ordini ha comunque una riga, con tutto vuoto: `COUNT(*)` direbbe 1, `COUNT(o.id)` dice giustamente 0.

### Passo 4: i soldi contati due volte

Quanto hanno speso i clienti che hanno scritto all'assistenza? La query più naturale unisce ordini e ticket. `WITH` serve a dare un nome a un risultato intermedio, per poi usarlo come se fosse una tabella. Si chiama **CTE** (*common table expression*).

```python
true = ask("SELECT SUM(amount) AS s FROM orders")["s"][0]
wrong = ask("""
SELECT SUM(o.amount) AS s
FROM orders o JOIN tickets t ON t.customer_id = o.customer_id
""")["s"][0]
right = ask("""
WITH spent AS (SELECT customer_id, SUM(amount) AS total FROM orders GROUP BY customer_id),
     asked AS (SELECT customer_id, COUNT(*) AS n FROM tickets GROUP BY customer_id)
SELECT SUM(spent.total) AS s, COUNT(*) AS n
FROM spent LEFT JOIN asked ON asked.customer_id = spent.customer_id
""")
with_ticket = ask("""
SELECT SUM(amount) AS s FROM orders
WHERE customer_id IN (SELECT customer_id FROM tickets)
""")["s"][0]
print(f"spent by everybody:                {true:,.0f}")
print(f"spent by those who wrote to us:    {with_ticket:,.0f}")
print(f"the same, joining the two tables:  {wrong:,.0f}   (x {wrong / with_ticket:.2f})")
print(f"one row per customer, then join:   {right['s'][0]:,.0f}")
```
```text
spent by everybody:                505,757
spent by those who wrote to us:    268,624
the same, joining the two tables:  419,618   (x 1.56)
one row per customer, then join:   505,757
```

La risposta giusta è 268.624. L'unione diretta dice 419.618, cioè il 56% in più. Chi ha scritto tre volte all'assistenza ha tutti i suoi ordini contati tre volte.

L'ultima riga mostra il metodo sicuro: due riassunti con una riga per cliente, poi l'unione. Il totale torna uguale a quello di partenza, 505.757. **Confronta sempre un totale prima e dopo ogni unione**: è il controllo più semplice che esista, e scopre quasi tutti gli errori di questo tipo.

### Passo 5: le trappole di NULL

Sei modi di contare i clienti. `IS` è come `=`, ma sa gestire i vuoti.

```python
def count(condition):
    return ask(f"SELECT COUNT(*) AS n FROM customers WHERE {condition}")["n"][0]

print("all customers:           ", count("1 = 1"))
print("city = 'Milano':         ", count("city = 'Milano'"))
print("city <> 'Milano':        ", count("city <> 'Milano'"))
print("city IS NULL:            ", count("city IS NULL"))
print("city IS NOT 'Milano':    ", count("city IS NOT 'Milano'"))
print("not in ('Roma', NULL):   ", count("city NOT IN ('Roma', NULL)"))
```
```text
all customers:            3000
city = 'Milano':          1219
city <> 'Milano':         1488
city IS NULL:             293
city IS NOT 'Milano':     1781
not in ('Roma', NULL):    0
```

"Milano" e "non Milano" insieme fanno 2.707, non 3.000. I 293 che mancano hanno la città vuota.

L'ultima riga è la più insidiosa: basta un `NULL` nell'elenco di `NOT IN` e il risultato è **zero righe**, sempre. "È diverso da Roma e diverso da uno sconosciuto?" Nessuno può dirlo. Succede spesso quando l'elenco arriva da un'altra query, e chi lo legge conclude che non ci sono clienti.

### Passo 6: ogni riga guarda le precedenti

`LAG(day)` è il valore di `day` nella riga prima. `julianday` trasforma una data in un numero di giorni, così la differenza si può calcolare. `WINDOW w AS` evita di ripetere la stessa finestra tre volte.

```python
print(ask("""
SELECT customer_id, day, amount,
       ROW_NUMBER() OVER w                        AS nth,
       ROUND(SUM(amount) OVER w, 2)               AS spent_so_far,
       julianday(day) - julianday(LAG(day) OVER w) AS days_since
FROM orders
WHERE customer_id = 6
WINDOW w AS (PARTITION BY customer_id ORDER BY day)
LIMIT 6
""").to_string(index=False))
```
```text
 customer_id        day  amount  nth  spent_so_far  days_since
           6 2025-02-16   29.21    1         29.21         NaN
           6 2025-05-30   25.57    2         54.78       103.0
           6 2025-05-31   50.93    3        105.71         1.0
           6 2025-06-18   49.49    4        155.20        18.0
           6 2025-06-23   35.14    5        190.34         5.0
           6 2025-07-14   56.79    6        247.13        21.0
```

Il primo ordine non ha un precedente, quindi `days_since` è vuoto. Dal secondo in poi si vede il ritmo di questo cliente: 103 giorni di pausa, poi acquisti sempre più ravvicinati. È una feature che `GROUP BY` da solo non saprebbe calcolare.

`ROW_NUMBER` ha anche un altro uso molto comune: con `ORDER BY day DESC` la riga numero 1 è la più recente. Tenendo solo quella ottieni "l'ultimo ordine di ogni cliente", oppure elimini i doppioni.

### Passo 7: la tabella di training

Ecco la query intera. Sembra lunga, ma è fatta di pezzi che conosci: quattro CTE da una riga per cliente, poi tre `LEFT JOIN` a partire dai clienti. `:cutoff` è un parametro, a cui Python darà un valore.

```python
TABLE = """
WITH past AS (SELECT * FROM orders WHERE day < :features_until),
spent AS (
    SELECT customer_id, COUNT(*) AS n_orders, AVG(amount) AS avg_amount,
           julianday(:cutoff) - julianday(MAX(day)) AS days_since_last
    FROM past GROUP BY customer_id),
asked AS (
    SELECT customer_id, COUNT(*) AS n_tickets
    FROM tickets WHERE day < :features_until GROUP BY customer_id),
future AS (
    SELECT DISTINCT customer_id FROM orders
    WHERE day >= :cutoff AND day < date(:cutoff, '+30 days'))
SELECT c.id, julianday(:cutoff) - julianday(c.joined) AS age,
       COALESCE(s.n_orders, 0) AS n_orders, s.avg_amount, s.days_since_last,
       COALESCE(a.n_tickets, 0) AS n_tickets,
       f.customer_id IS NOT NULL AS buys_again
FROM customers c
LEFT JOIN spent s ON s.customer_id = c.id
LEFT JOIN asked a ON a.customer_id = c.id
LEFT JOIN future f ON f.customer_id = c.id
WHERE c.joined < :cutoff
"""

def training_table(cutoff, features_until=None):
    values = {"cutoff": cutoff, "features_until": features_until or cutoff}
    return pd.read_sql_query(TABLE, db, params=values)

table = training_table("2025-09-01")
print(table.head(4).round(1).to_string(index=False))
print(len(table), "customers, who buys again:", f"{table['buys_again'].mean():.1%}")
```
```text
 id   age  n_orders  avg_amount  days_since_last  n_tickets  buys_again
  1   4.0         0         NaN              NaN          0           0
  2 199.0         0         NaN              NaN          0           0
  3  99.0         0         NaN              NaN          0           0
  4  29.0         0         NaN              NaN          1           1
2718 customers, who buys again: 29.2%
```

2.718 clienti già registrati il 1° settembre, il 29,2% dei quali ricompra. Tre scelte da notare:

- `n_orders` vuoto diventa 0, perché chi non compare ha davvero zero ordini;
- `avg_amount` vuoto resta vuoto, perché la spesa media di chi non ha comprato **non esiste**. Il gradient boosting di scikit-learn gestisce i vuoti da solo;
- `buys_again` guarda da `cutoff` in poi, tutte le altre colonne solo prima.

Il cutoff è un parametro, e questo è un vantaggio enorme: la stessa query costruisce la tabella di settembre, quella di ottobre e quella di ogni mese a venire.

### Passo 8: che cosa succede se sbirci

Addestriamo a settembre e facciamo l'esame a ottobre. `peeking` è la tabella di chi si è dimenticato la condizione sulle date: conta anche gli ordini successivi al taglio. È l'errore più comune, perché la query "conta gli ordini di ogni cliente" sembra innocua.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

def exam(train, test):
    model = HistGradientBoostingClassifier(max_iter=60, max_depth=3, random_state=0)
    x = [c for c in train if c not in ("id", "buys_again")]
    model.fit(train[x], train["buys_again"])
    return roc_auc_score(test["buys_again"], model.predict_proba(test[x])[:, 1])

october = training_table("2025-10-01")                      # what the app will really see
peeking = training_table("2025-09-01", features_until="2026-01-01")
fake_exam = training_table("2025-10-01", features_until="2026-01-01")
print(f"careless table, careless exam: AUC {exam(peeking, fake_exam):.3f}")
print(f"careless table, real exam:     AUC {exam(peeking, october):.3f}")
print(f"right table, real exam:        AUC {exam(table, october):.3f}")
```
```text
careless table, careless exam: AUC 0.968
careless table, real exam:     AUC 0.688
right table, real exam:        AUC 0.767
```

Con l'errore anche nell'esame, l'AUC è 0,968: un trionfo. Nella realtà, dove il futuro non si conosce, lo stesso modello scende a 0,688. Il modello costruito con la tabella giusta sembrava più modesto e invece è il migliore dei due: 0,767.

Se un modello ti dà un risultato troppo bello, la prima cosa da rileggere è la query, non l'algoritmo.

### Passo 9: un indice e un parametro

`EXPLAIN QUERY PLAN` chiede al database **come** intende eseguire una query, senza eseguirla. Poi proviamo a cercare i clienti di una città scritta da uno sconosciuto in una casella di ricerca.

```python
QUERY = "SELECT SUM(amount) FROM orders WHERE customer_id = ?"

def plan(query, *values):
    return db.execute("EXPLAIN QUERY PLAN " + query, values).fetchone()[-1]

print("before:", plan(QUERY, 6))
db.execute("CREATE INDEX orders_by_customer ON orders (customer_id, day)")
print("after: ", plan(QUERY, 6))
print("rows in the table:", len(orders), "  rows of customer 6:",
      ask("SELECT COUNT(*) AS n FROM orders WHERE customer_id = 6")["n"][0])

name = "x' OR 'a' = 'a"                                     # typed by someone in a search box
unsafe = ask(f"SELECT * FROM customers WHERE city = '{name}'")
safe = ask("SELECT * FROM customers WHERE city = ?", name)
print("customers shown, pasting the text:", len(unsafe), "  with a parameter:", len(safe))
```
```text
before: SCAN orders
after:  SEARCH orders USING INDEX orders_by_customer (customer_id=?)
rows in the table: 10559   rows of customer 6: 9
customers shown, pasting the text: 3000   with a parameter: 0
```

Prima `SCAN`: legge tutte le 10.559 righe. Dopo `SEARCH`: va dritto alle 9 del cliente 6. Con così pochi dati non noteresti la differenza. Con cento milioni di righe sono secondi contro millesimi.

La seconda parte è una questione di sicurezza. Incollando il testo dentro la query, `x' OR 'a' = 'a` diventa una condizione sempre vera, e lo sconosciuto vede tutti i 3.000 clienti. È la **SQL injection**. Con il punto interrogativo il testo resta un testo: nessuna città si chiama così, zero risultati. **Non costruire mai una query incollando valori che arrivano da fuori.**

Per eseguirlo: `python learn.py run 23`.

## In produzione

### Dove girano le query di un'azienda

Ci sono due famiglie di database, e conviene sapere con quale stai parlando.

| | Database dell'applicazione | Data warehouse |
|---|---|---|
| Esempi | PostgreSQL, MySQL | BigQuery, Snowflake, Redshift, Databricks SQL |
| Fatto per | Poche righe alla volta, tante volte al secondo | Riassumere miliardi di righe |
| Come salva i dati | Per righe | Per colonne |
| Che cosa si paga | Il server acceso | Spesso i dati letti da ogni query |

**Non lanciare una query pesante sul database dell'applicazione**: rallenteresti il sito mentre i clienti comprano. I dati vengono copiati nel warehouse, di solito ogni notte, e lì puoi lavorare tranquillo. Dove si paga per dati letti, `SELECT *` su una tabella enorme ha un prezzo: chiedi solo le colonne che ti servono.

### SQL o pandas?

| Conviene SQL | Conviene pandas |
|---|---|
| Filtrare, unire, raggruppare tanti dati | Esplorare una tabella già piccola |
| Il risultato è molto più piccolo dei dati di partenza | Grafici, calcoli insoliti, NumPy |
| La stessa tabella serve ad altre persone | Prove che butterai via |

La regola: **porta il calcolo dove stanno i dati**, non i dati dove sta il calcolo. Scaricare 50 milioni di righe per poi fare un `groupby` in pandas è lento, e spesso riempie la memoria. Se invece hai file CSV o Parquet sul PC, **DuckDB** ci esegue sopra query SQL senza bisogno di un server.

### Le query sono codice

La tabella di training va trattata come il resto del progetto: file `.sql` nella repository, revisione da parte di un collega, controlli automatici. Molte aziende usano **dbt**, uno strumento che organizza le query in modelli collegati fra loro. Un controllo che vale sempre la pena:

```sql
-- must return zero rows: one row per customer, or a join has gone wrong
SELECT id, COUNT(*) AS copies
FROM training_table
GROUP BY id
HAVING COUNT(*) > 1;

-- in PostgreSQL: how will this query run, and how long does it really take?
EXPLAIN ANALYZE
SELECT customer_id, SUM(amount) FROM orders WHERE day >= '2025-06-01' GROUP BY customer_id;
```

### Più tagli, più esempi

Con un solo cutoff hai un esempio per cliente. Puoi costruire la tabella il 1° giugno, il 1° luglio e il 1° agosto, poi metterle una sotto l'altra: tre volte gli esempi, e il modello vede stagioni diverse. Due attenzioni:

- lo stesso cliente compare più volte, quindi il test deve venire **dopo** nel tempo, come nella lezione sulle serie temporali;
- tra l'ultimo taglio del training e quello del test lascia almeno 30 giorni, la durata della risposta. Altrimenti le risposte del training contengono giorni dell'esame.

## Errori tipici

**Partire dalla tabella degli ordini.** Chi non ha mai comprato non c'è. Parti sempre dall'elenco completo di chi vuoi prevedere, poi aggiungi il resto con `LEFT JOIN`.

**Unire prima di riassumere.** Due tabelle con più righe per cliente si moltiplicano. Prima una riga per cliente, poi l'unione. E confronta un totale prima e dopo.

**Un filtro che annulla il LEFT JOIN.** `LEFT JOIN orders o ... WHERE o.amount > 0` elimina chi non ha ordini, perché per loro `amount` è vuoto. La condizione va dentro l'`ON`, oppure in una CTE prima dell'unione.

**Dimenticare i NULL.** `<>` e `NOT IN` li scartano in silenzio. Prima di usare una colonna, conta quanti vuoti ha.

**Usare la data di oggi.** `date('now')` in una query di training fa cambiare le feature a ogni esecuzione, e non potrai più rifare lo stesso esperimento. Il cutoff è un parametro.

**Fidarsi di una colonna che viene riscritta.** `customers.status = 'chiuso'` oggi è vero, ma il giorno del taglio non lo era ancora. Se la tabella conserva solo l'ultimo valore, quella colonna racconta il futuro.

## Le parole da ricordare

| Termine | Che cosa significa |
|---|---|
| SQL | La lingua per interrogare un database |
| Query | Una richiesta scritta in SQL |
| Chiave primaria | La colonna che identifica una riga |
| Chiave esterna | Il codice di una riga che sta in un'altra tabella |
| JOIN, LEFT JOIN | Unire due tabelle, scartando o tenendo chi non ha un abbinamento |
| Fan-out | Righe che si moltiplicano perché la chiave si ripete da entrambe le parti |
| NULL | Un valore sconosciuto, diverso da zero |
| CTE | Un risultato intermedio con un nome, scritto con `WITH` |
| Window function | Un calcolo sulle righe vicine che non le comprime |
| Cutoff | La data che separa le feature dalla risposta |
| Indice | Un elenco ordinato che evita di leggere tutta la tabella |
| Data warehouse | Un database fatto per riassumere grandi quantità di dati |

## Esercizio: Una tabella di training senza trucchi

Tre tabelle: clienti, ordini, visite al sito. Da qui devi ricavare le righe con cui addestrare un modello che prevede chi comprerà nei prossimi giorni. Il codice Python serve solo a lanciare la query: il lavoro lo fa l'SQL, su SQLite.

- **`training_rows`** crea una riga per ogni cliente iscritto prima di `today`. Le feature guardano solo al passato, l'etichetta solo al futuro. Anche chi non ha mai comprato deve comparire. *Suggerimento: riassumi ordini e visite ognuno per conto suo, in due `WITH`, e solo dopo uniscili ai clienti con `LEFT JOIN`. Se unisci prima, ogni ordine si ripete per ogni visita e la spesa si gonfia.*
- **`largest_orders`** restituisce i `k` ordini più grandi di ogni cliente. *Suggerimento: `ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...)`. Non puoi filtrare una window function nello stesso `SELECT`: mettila in una sottoquery.*

I test controllano i giorni di confine: un ordine fatto proprio `today` appartiene al futuro.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 23
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **A mano.** Ada ha 3 ordini e 2 ticket, Bruno 1 ordine e nessun ticket, Carla nessun ordine e 4 ticket. Quante righe dà `orders JOIN tickets` sul codice cliente? E `orders LEFT JOIN tickets`? *Suggerimento: usa la formula, poi aggiungi chi resta senza abbinamento a sinistra.*
2. **Il primo acquisto.** Scrivi una query che dà, per ogni cliente, il giorno e l'importo del **primo** ordine. *Suggerimento: `ROW_NUMBER()` in una CTE, poi `WHERE nth = 1`.*
3. **Due feature nuove.** Aggiungi alla tabella di training la spesa degli ultimi 30 giorni prima del taglio e il numero medio di giorni tra un ordine e il successivo. L'AUC di ottobre migliora? *Suggerimento: per la seconda calcola `LAG` in una CTE e la media in quella dopo.*
4. **Tre tagli.** Costruisci il training con i tagli del 1° giugno, 1° luglio e 1° agosto e fai l'esame il 1° ottobre. Confronta l'AUC con quella di un taglio solo. *Suggerimento: `pd.concat` di tre chiamate a `training_table`.*

**Hai finito quando** la tua tabella ha esattamente una riga per cliente, il totale degli importi coincide con quello della tabella degli ordini, e sai indicare per ogni colonna quale condizione le impedisce di vedere il futuro.

## Mettiti alla prova

**1. Vuoi una riga per ogni cliente, compresi quelli senza ordini. Che cosa usi?**

- **A.** `JOIN` tra customers e orders
- **B.** `LEFT JOIN` partendo da customers
- **C.** `WHERE` con una condizione sugli ordini

<details>
<summary>Risposta</summary>

**B.** LEFT JOIN conserva tutte le righe della tabella di sinistra. Nella lezione, con JOIN spariscono 677 clienti su 3.000.

</details>

**2. Un cliente ha 4 ordini e 3 ticket. Unisci le due tabelle sul codice cliente: quante righe ottieni per lui?**

- **A.** 7
- **B.** 4
- **C.** 12

<details>
<summary>Risposta</summary>

**C.** Ogni ordine si abbina a ogni ticket: 4 × 3. Se poi sommi gli importi, li conti tre volte.

</details>

**3. La colonna city a volte è vuota (NULL). Che cosa restituisce `WHERE city <> 'Milano'`?**

- **A.** Chi abita altrove, ma non chi ha la città vuota
- **B.** Tutti quelli che non sono di Milano, vuoti compresi
- **C.** Un errore

<details>
<summary>Risposta</summary>

**A.** Un confronto con NULL non dà né vero né falso, ma sconosciuto. WHERE tiene solo ciò che è vero.

</details>

**4. Che differenza c'è tra `GROUP BY` e una window function?**

- **A.** Nessuna, sono due modi di scrivere la stessa cosa
- **B.** Le window function funzionano solo con le date
- **C.** GROUP BY lascia una riga per gruppo, la window function tiene tutte le righe e aggiunge una colonna

<details>
<summary>Risposta</summary>

**C.** Per questo con le window function puoi calcolare totali progressivi e confrontare ogni riga con la precedente.

</details>

**5. Prevedi chi comprerà a settembre. Fino a quale giorno puoi guardare gli ordini per calcolare le feature?**

- **A.** Fino al 31 agosto
- **B.** Fino a oggi, più dati ci sono meglio è
- **C.** Fino al 30 settembre

<details>
<summary>Risposta</summary>

**A.** Il 1° settembre il modello non conosce il futuro. Con le feature che sbirciano, l'AUC dell'esame dice 0,968 e nella realtà è 0,688.

</details>

## Per approfondire

- [PostgreSQL: Window Functions](https://www.postgresql.org/docs/current/tutorial-window.html)
- [SQLite: Query Planning](https://www.sqlite.org/queryplanner.html)
- [Use The Index, Luke!](https://use-the-index-luke.com/)

---

[← 22. Spiegare un modello: valori di Shapley, equità e regole](../../03-evaluating-a-model-properly/22-explainability-fairness/README.it.md) &nbsp;·&nbsp; [24. Dati grandi: Spark e Databricks →](../24-spark-databricks/README.it.md)
