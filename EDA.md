# Análise Exploratória dos Dados (EDA)

**Dataset:** Amazon US Customer Reviews — Beauty e Electronics  
**Amostra:** 200.000 reviews (20.000 por estrela por categoria)  
**Período coberto:** julho de 1999 a agosto de 2015

---

## 1. Visão Geral da Amostra

| Métrica | Valor |
|---|---|
| Total de reviews | 200.000 |
| Categorias | Beauty, Electronics |
| Reviews por categoria | 100.000 cada |
| Reviews por estrela (por categoria) | 20.000 cada |
| Período | 1999-07-01 → 2015-08-31 |
| Duplicatas (review_id) | 0 |
| Nulos relevantes | 1 em `product_title`, 5 em `review_headline` |

A amostra está perfeitamente balanceada por design — reservoir sampling estratificado por `star_rating`, conforme documentado no relatório. A qualidade dos dados é alta: ausência de duplicatas e valores nulos negligenciáveis.

---

## 2. Distribuição de Ratings

![Distribuição de Ratings](eda_images/01_rating_distribution.png)

Por construção, cada classe tem exatamente 20.000 reviews em ambas as categorias. Esta uniformidade é intencional e contrasta com o dataset original, onde cerca de 55–60% das reviews têm 5 estrelas.

---

## 3. Comprimento das Reviews

### 3.1 Como o comprimento foi medido

O word count foi calculado dividindo o texto bruto por espaço em branco (`split()`). Isso é uma **aproximação**, não tokenização linguística. Na prática, "don't" conta como 1 palavra, "product." conta como 1 (ponto incluso), e "state-of-the-art" conta como 1. Uma tokenização com NLTK quebraria esses casos em múltiplos tokens.

Para a EDA, essa aproximação é suficiente — o objetivo é comparar o comprimento relativo entre categorias e entre classes de rating, não obter uma contagem exata de tokens. As contagens precisas virão na etapa de pré-processamento.

### 3.2 Estatísticas gerais

| Categoria | Média (palavras) | Mediana | Std | Máximo |
|---|---:|---:|---:|---:|
| Beauty | 96.2 | 71 | 85.0 | 4.098 |
| Electronics | 126.5 | 84 | 146.4 | 7.740 |
| **Global** | **111.3** | **77** | — | **7.740** |

![Distribuição de Comprimento](eda_images/02_word_count_distribution.png)

Dois padrões se destacam:

- **Electronics produz reviews mais longas**: mediana 84 palavras vs. 71 em Beauty, e cauda muito mais longa (max 7.740 vs. 4.098). Avaliações de eletrônicos tendem a descrever especificações técnicas e cenários de uso, o que naturalmente gera textos mais extensos.
- **Distribuição assimétrica à direita em ambas**: a média é consideravelmente maior que a mediana (96 vs. 71 em Beauty; 127 vs. 84 em Electronics), evidenciando uma cauda de reviews muito longas que puxam a média para cima. A mediana é a medida mais representativa do comprimento típico.

### 3.2 Comprimento por número de estrelas

| Estrelas | Beauty (mediana) | Electronics (mediana) |
|:---:|---:|---:|
| 1★ | 71 | 78 |
| 2★ | 71 | 88 |
| 3★ | 71 | 89 |
| 4★ | 74 | 89 |
| 5★ | 69 | 77 |

![Comprimento por Rating](eda_images/03_wordcount_by_rating.png)

O comprimento varia pouco entre classes de rating, mas há um padrão sutil: reviews de 2 e 3 estrelas tendem a ser ligeiramente mais longas em Electronics. Uma hipótese razoável é que opiniões mistas exigem mais texto para justificar a ambivalência — o consumidor precisa explicar o que funcionou e o que não funcionou.

---

## 4. Evolução Temporal

![Reviews por Ano](eda_images/04_reviews_by_year.png)

| Período | Observação |
|---|---|
| 1999–2006 | Volume muito baixo, especialmente Beauty |
| 2007–2011 | Crescimento consistente nas duas categorias |
| 2012–2014 | Aceleração acentuada; pico de Beauty em 2014 (27.160 reviews) |
| 2015 | Dados parciais (até agosto) |

Electronics tem presença histórica maior no início do período (a Amazon começou como livraria e logo expandiu para eletrônicos), enquanto Beauty se torna a categoria dominante em volume a partir de 2013. O crescimento de ambas reflete a expansão geral do e-commerce americano na década de 2010.

> **Nota para análise:** a concentração de reviews na janela 2012–2015 (~65% da amostra) significa que o corpus reflete principalmente a linguagem e os produtos dessa época.

---

## 5. Compra Verificada

| Categoria | Verificadas | Não verificadas | % Verificadas |
|---|---:|---:|---:|
| Beauty | 72.424 | 27.576 | 72,4% |
| Electronics | 73.597 | 26.403 | 73,6% |
| **Total** | **146.021** | **53.979** | **73,0%** |

Aproximadamente 73% das reviews correspondem a compras verificadas pela Amazon. Este nível é consistente com a literatura — reviews verificadas tendem a ser mais credíveis e são frequentemente usadas como filtro de qualidade em estudos de análise de sentimento.

---

## 6. Utilidade das Reviews (Helpful Votes)

Do total de reviews, **60,8% receberam pelo menos um voto** de "helpful". A tabela abaixo mostra o helpful ratio médio (votos úteis / total de votos) por estrela:

| Estrelas | Beauty | Electronics |
|:---:|---:|---:|
| 1★ | 0.507 | 0.436 |
| 2★ | 0.423 | 0.383 |
| 3★ | 0.405 | 0.386 |
| 4★ | 0.400 | 0.409 |
| 5★ | 0.454 | 0.404 |

![Helpful Ratio](eda_images/05_helpful_ratio.png)

Reviews de 1 estrela têm o maior helpful ratio nas duas categorias — os leitores consideram mais útil ler sobre experiências negativas antes de comprar. Este padrão está bem documentado na literatura de comportamento do consumidor online.

---

## 7. Vocabulário por Categoria

### 7.1 Palavras mais frequentes (sem stopwords)

![Top Palavras](eda_images/06_top_words.png)

**Beauty — top 10:** product, hair, like, use, one, skin, would, get, used, good

**Electronics — top 10:** sound, one, would, good, use, like, get, great, quality, headphones

**Como a contagem foi feita:** o texto de cada review foi convertido para minúsculas e todas as sequências de 3 ou mais letras foram extraídas via regex (`[a-z]{3,}`). Em seguida, palavras presentes na lista de stopwords do NLTK foram removidas antes de contar as frequências.

Esse processo explica por que palavras muito comuns como "the", "and", "is" ou "to" não aparecem — elas estão na lista de stopwords e foram descartadas. Já "use" aparece porque, apesar de ser uma palavra comum, ela **não faz parte** da lista de stopwords padrão do NLTK.

Vale notar que essa contagem foi feita sobre o **texto bruto** — sem lemmatização. Isso significa que "hair" e "hairs", ou "use" e "used", são contados separadamente. Após a normalização (que inclui lemmatização), essas formas seriam unificadas e as contagens reais de cada termo seriam maiores. A análise de vocabulário mais precisa será feita após o pré-processamento.

As diferenças de vocabulário entre os domínios são evidentes: Beauty gira em torno de atributos de produto (hair, skin) e experiências sensoriais, enquanto Electronics se concentra em desempenho (sound, quality) e categorias de produto (headphones). Palavras genéricas como "use", "like" e "get" aparecem nas duas listas, o que reforça a importância de técnicas como TF-IDF para ponderar termos realmente discriminativos.

### 7.2 Vocabulário por sentimento: 1★ vs 5★

![Palavras por Sentimento](eda_images/07_words_sentiment.png)

O contraste entre reviews negativas (1★) e positivas (5★) é visível no vocabulário:

- **Reviews negativas** tendem a incluir palavras de avaliação direta ("product", "return", "back") e descritores de problema.
- **Reviews positivas** tendem a incluir palavras de recomendação e satisfação ("great", "love", "works", "perfect").

Este padrão é um sinal positivo para os modelos de classificação — o vocabulário carrega informação discriminativa mesmo antes de qualquer engenharia de features.

---

## 8. Comprimento Médio de Palavra

| Categoria | Média (chars/palavra) | Mediana |
|---|---:|---:|
| Beauty | 5.31 | 5.28 |
| Electronics | 5.42 | 5.40 |

Electronics apresenta palavras ligeiramente mais longas, consistente com o uso de terminologia técnica (especificações, nomes de modelos, jargão de hardware). A diferença é pequena mas pode ter impacto em métricas de tokenização.

---

## 9. Qualidade dos Dados

| Coluna | Nulos | % |
|---|---:|---:|
| `product_title` | 1 | ~0% |
| `review_headline` | 5 | ~0% |
| Todas as outras | 0 | 0% |

O corpus está praticamente livre de valores ausentes nas colunas relevantes para NLP (`review_body`, `star_rating`, `product_category`). Os 6 registros com nulos são em campos secundários e não afetam o pipeline.

---

## 10. Nota Metodológica: EDA antes ou depois da normalização?

A EDA foi realizada sobre a **amostra bruta**, antes de qualquer tokenização ou normalização. Essa é a prática padrão para análises estruturais do corpus — distribuição de ratings, comprimento das reviews, evolução temporal, valores nulos e compra verificada não dependem de como o texto é processado.

Para a **análise de vocabulário** (seção 7), o texto bruto introduz limitações conhecidas:

- "Hair" e "hair" são tratados como palavras diferentes (resolvido pela normalização para minúsculas, que já foi aplicada aqui)
- "use" e "used" são contados separadamente (resolvido por lemmatização)
- Pontuação colada às palavras ("great!") pode criar tokens espúrios (resolvido por tokenização adequada)

A contagem de vocabulário da seção 7 serve para uma **leitura inicial** do corpus. A análise definitiva, com frequências pós-lematização, está na seção 12 abaixo.

---

## 11. Síntese

| Aspecto | Achado |
|---|---|
| Balanceamento | Perfeito por design (20k/estrela/categoria) |
| Comprimento | Mediana de 77 palavras globalmente; Electronics ~18% mais longo que Beauty |
| Domínio temporal | Concentração em 2012–2015; dados anteriores a 2007 são residuais |
| Verificação | 73% das reviews são compras verificadas |
| Utilidade | Reviews negativas (1★) são consideradas mais úteis pelos leitores |
| Vocabulário | Domínios claramente distintos; sinal discriminativo visível antes do pré-processamento |
| Qualidade | Zero duplicatas, nulos negligenciáveis — corpus pronto para pré-processamento |

---

## 12. Vocabulário Pós-Normalização

Após a implementação completa do pré-processamento (Seção 3 do notebook) — tokenização, remoção de stopwords e lemmatização — é possível obter uma visão definitiva do vocabulário do corpus.

### 12.1 Impacto da Normalização Morfológica

![Redução de Vocabulário](eda_images/08_vocab_reduction.png)

Valores medidos sobre amostra de 40.000 reviews (4.000 por estrela por categoria):

| Representação | Vocabulário | Redução vs. bruto |
|---|---:|---:|
| Tokens brutos (sem stopwords) | 41.470 | — |
| Após stemming (Porter) | 28.121 | **32,2%** |
| Após lemmatização (WordNet) | 36.116 | **12,9%** |

**Interpretação:** o stemming reduz o vocabulário 2,5× mais que a lemmatização (−13.349 vs. −5.354 tipos únicos). Essa diferença ocorre porque o Porter Stemmer colapsa formas que a lemmatização mantém separadas — por exemplo, `"abbreviated"` e `"abbreviations"` tornam-se ambas `"abbrevi"` (stem), mas seus lemas são `"abbreviate"` e `"abbreviation"` (formas distintas). O stemming também produz formas não-palavras como `"qualiti"`, `"realli"`, `"headphon"` e `"batteri"`, o que prejudica a interpretabilidade e a compatibilidade com léxicos externos como o VADER.

### 12.2 Word Clouds Pós-Lematização

As nuvens de palavras abaixo refletem os **lemas** mais frequentes após remoção de stopwords — uma representação mais precisa do vocabulário efetivo de cada domínio do que a análise bruta da seção 7.

![Word Clouds Lemmatizadas](eda_images/09_wordcloud_lemmatized.png)

**Beauty:** os lemas dominantes refletem atributos de produto (hair, skin, product), experiências de uso (use, work, feel) e avaliações qualitativas (love, good, great). A unificação de "smells"/"smell" e "loves"/"love"/"loved" por lemmatização concentra o sinal em formas únicas.

**Electronics:** lemas dominantes incluem termos de desempenho (sound, quality, work), categorias de produto (headphone, speaker, battery) e especificações de uso (charge, connect, power). A lemmatização unifica "headphones" → "headphone" e "batteries" → "battery", concentrando o sinal em menos features.

**Top 20 lemas observados no corpus real (ambas as categorias combinadas):**

| Rank | Lema | Rank | Lema |
|:---:|---|:---:|---|
| 1 | use | 11 | make |
| 2 | product | 12 | great |
| 3 | work | 13 | look |
| 4 | like | 14 | really |
| 5 | good | 15 | try |
| 6 | sound | 16 | quality |
| 7 | well | 17 | even |
| 8 | hair | 18 | much |
| 9 | buy | 19 | come |
| 10 | time | 20 | go |

Nota: `"buy"` aparece no top 10 dos lemas (consolidando *bought*, *buying*, *buys*, *buyed*) mas não aparecia no top 20 dos tokens brutos — um exemplo claro do ganho semântico da lemmatização para análise de sentimento e intenção de compra.

**Diferença vs. seção 7:** a análise pós-lemmatização confirma os achados da EDA inicial com maior precisão. Os dois domínios mantêm vocabulários claramente distintos, e os termos mais representativos emergem com maior peso por estarem consolidados. Esta separação lexical é um sinal favorável para os classificadores da Seção 5 do notebook.
