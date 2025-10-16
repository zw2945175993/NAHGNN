# NAHGNN on the four medium-scale datasets

## Training

To reproduce the results of NAHGNN on four medium-scale datasets, please run following commands.

For **DBLP**:

```bash
python main.py --dataset DBLP --lr 0.001 --input-drop 0.25 --num-hops 6 --aware-hops 1 
```

For **ACM**:

```bash
python main.py --dataset ACM --lr 0.0002 --input-drop 0.45 --num-hops 6 --aware-hops 1 
```

For **IMDB**:

```bash
python main.py --dataset IMDB --lr 0.001 --input-drop 0.75 --num-hops 4 --aware-hops 1 
```

For **Freebase**:

```bash
python main.py --dataset Freebase --lr 0.001 --input-drop 0.25 --num-hops 4 --aware-hops 1 
```


