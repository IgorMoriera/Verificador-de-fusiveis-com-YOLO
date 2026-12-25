# Pré-rotulação das 16 fotos reais

Resultado: **16 fotos, 1.096 caixas YOLO, 0 inválidas**, em `data/box_yolo/` (imagens em `images/all`, rótulos em
`labels/all`, conferência visual em `review/`, relatório em `report.json`).

| Classe | Caixas | | Classe | Caixas |
|---|---|---|---|---|
| 5A | 192 | | 25A | 142 |
| 7,5A | 160 | | 30A | **0** |
| 10A | 207 | | slot vazio | 268 |
| 15A | 80 | | 20A | 47 |

![revisão](img/prerotulacao_16_fotos.jpg)

*Só a área dos fusíveis; a cor da moldura é a classe.*

## Descoberta que muda o plano: as 16 fotos são UMA configuração só

As fotos 2484–2496 são a mesma caixa, com os mesmos fusíveis nos mesmos slots, vistas de ângulos um pouco
diferentes; as 2498–2500 são a mesma caixa de novo, com etiqueta e mão na foto. A conferência de cor entre
fotos confirma: depois de alinhadas, a diferença mediana de cor por slot em relação ao padrão é de 1 a 8
(Lab, com o brilho pesando menos que o matiz), ou seja, praticamente nenhum slot mudou.

Consequências:

1. **O "padrão" (golden) existe de graça**: é essa configuração. Ela está em `configs/golden/box_a_classes.yaml`.
2. **Não há nenhuma foto real de caixa com erro.** Os cenários "fusível errado" só podem vir de sintético ou da
   troca de fusíveis dentro das fotos reais (próximo passo).
3. **Risco de decorar o layout.** Treinando só com as 16 fotos, o modelo pode aprender "nesta posição da caixa há
   um 7,5A" em vez de "isto é um 7,5A". Por isso o treino precisa misturar configurações aleatórias.
4. **Validação:** acertar nas 16 fotos mede robustez a ponto de vista, não a configuração nova. Sugestão de
   divisão: treino = 2484–2496, teste de ponto de vista = 2498–2500 (fundo, luz e enquadramento diferentes).
5. **Não existe 30A nesta caixa.** Esse ampère só será aprendido pelo sintético.

## Como foi feito (e por que não só "detectar por cor")

A detecção por cor sozinha acertou vermelhos, azuis, limão e cremes, mas perdeu os marrons escuros na sombra e
confundiu 10A com 7,5A. Como a caixa é rígida, o caminho robusto foi outro:

```
foto-padrão (IMG_2490)  ──► grade de 69 slots (colunas ajustadas nos fusíveis detectados + 4ª coluna medida com régua)
        │                          │
        │                   classe de cada slot LIDA nos números/cores (configs/golden/box_a_classes.yaml)
        ▼
outras 15 fotos ──► SIFT + RANSAC acham a homografia ──► os 69 slots vão junto ──► rótulos YOLO
        │
        └─► conferência independente: "desentorta" a foto e compara a cor de cada slot com a do padrão
```

| Script | Função |
|---|---|
| `src/fusecheck/prep_box_photos.py` | `.DNG` (JPEG de iPhone) → JPEG, aplicando a orientação EXIF |
| `src/fusecheck/prelabel.py` | Máscara de cor + classificador por matiz (usado só para achar a geometria) |
| `src/fusecheck/golden_grid.py` | Grade de slots da foto-padrão (passo, inclinação, vazios) + classes lidas |
| `src/fusecheck/propagate_labels.py` | Homografia, rótulos YOLO, conferência de cor, imagens de revisão |

## Slots sinalizados (fora dos rótulos de treino)

8 slots, em 4 fotos, têm cor muito diferente do padrão e **não entraram** no rótulo, mas aparecem em magenta nas
imagens de `review/`: 2484 (`c0r21`), 2493 e 2494 (`c2r0`), 2496 (`c0r18`, `c0r19`, `c0r20`, `c3r4`, `c3r5`).
Os três de baixo da 2496 são oclusão real: o relé preto, mais perto da câmera, cobre o lado direito dos fusíveis.
Rótulo com caixa inteira num fusível 25% visível ensinaria errado.

## O que conferir (limites)

1. **A leitura do padrão é o ponto único de falha.** Os 69 slots da foto IMG_2490 foram lidos por mim a partir de
   recortes ampliados; as outras 15 fotos herdam essa leitura. A conferência de cor entre fotos garante que
   *as fotos são consistentes entre si*, não que a leitura do padrão esteja certa. Vale uma conferência sua:
   ![padrão](img/padrao_golden.jpg)
2. **As caixas são aproximadas** (±10–20 px nas fotos de ponto de vista mais diferente), porque uma homografia
   trata a caixa como um plano e os fusíveis são mais altos que o plástico.
3. **A caixa inclui a parede frontal do fusível**, não só a face superior. O sintético usa só a face; ao misturar
   os dois conjuntos isso é uma pequena inconsistência (vale alinhar antes do treino final).
4. A 4ª coluna (cavidades vazias) foi medida na régua, com erro maior que as outras.

## Próximo passo natural: trocar fusíveis dentro das fotos reais

Agora que há uma grade de slots e rótulos por foto, dá para **substituir** o fusível de um slot por outro (recorte
de outro slot, com a perspectiva do mesmo slot), mantendo luz, sombra e fundo reais. Isso cria configurações
novas e "fusível errado" realistas, resolvendo os pontos 2 e 3 acima.
