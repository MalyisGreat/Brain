# RHM Scaling Study

- best variant tested: `research_sparse_assoclite`
- models: gru, transformer, rhm_base, rhm_best
- param widths: 0.75, 1.0, 1.5
- data bytes: 150000, 600000, 1200000
- max updates per run: 6

## Main Findings

- On `fineweb_edu`, the best fixed-width model was `transformer` with val loss `3.5049` and `17918.9` tokens/sec.
- On `tinystories`, the best fixed-width model was `rhm_base` with val loss `3.4589` and `85.1` tokens/sec.
- On `wikitext`, the best fixed-width model was `rhm_base` with val loss `3.5156` and `85.9` tokens/sec.
- On `ultrachat`, the best fixed-width model was `rhm_base` with val loss `3.4764` and `85.8` tokens/sec.

## Scaling Fits

- param | fineweb_edu | gru: slope=-0.3134, r2=0.950
- param | fineweb_edu | transformer: slope=-0.1083, r2=0.619
- param | fineweb_edu | rhm_base: slope=-0.2122, r2=0.901
- param | fineweb_edu | rhm_best: slope=-0.2004, r2=0.893
- param | tinystories | gru: slope=-0.3608, r2=0.980
- param | tinystories | transformer: slope=-0.1220, r2=0.855
- param | tinystories | rhm_base: slope=-0.2301, r2=0.954
- param | tinystories | rhm_best: slope=-0.2379, r2=0.920
- data | fineweb_edu | gru: slope=-0.0018, r2=1.000
- data | fineweb_edu | transformer: slope=0.0010, r2=1.000
- data | fineweb_edu | rhm_base: slope=-0.0009, r2=1.000
- data | fineweb_edu | rhm_best: slope=0.0008, r2=1.000

## Example Outputs

### fineweb_edu | gru

Prompt:
```text
The Independent Jane
For all the love, romance and scandal in Jane Austen’s books, what they are
```
Completion:
```text
The Independent Jane
For all the love, romance and scandal in Jane Austen’s books, what they are s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s s
```

### fineweb_edu | transformer

Prompt:
```text
The Independent Jane
For all the love, romance and scandal in Jane Austen’s books, what they are
```
Completion:
```text
The Independent Jane
For all the love, romance and scandal in Jane Austen’s books, what they aren oooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooo
```

### fineweb_edu | rhm_base

Prompt:
```text
The Independent Jane
For all the love, romance and scandal in Jane Austen’s books, what they are
```
Completion:
```text
The Independent Jane
For all the love, romance and scandal in Jane Austen’s books, what they are                                                                                
```

### fineweb_edu | rhm_best

Prompt:
```text
The Independent Jane
For all the love, romance and scandal in Jane Austen’s books, what they are
```
Completion:
```text
The Independent Jane
For all the love, romance and scandal in Jane Austen’s books, what they are                                                                                
```

### tinystories | gru

Prompt:
```text
One day, a little girl named Lily found a needle in her room. She knew it was difficult to play 
```
Completion:
```text
One day, a little girl named Lily found a needle in her room. She knew it was difficult to play  a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a
```

### tinystories | transformer

Prompt:
```text
One day, a little girl named Lily found a needle in her room. She knew it was difficult to play 
```
Completion:
```text
One day, a little girl named Lily found a needle in her room. She knew it was difficult to play                                                                                 
```

### tinystories | rhm_base

Prompt:
```text
One day, a little girl named Lily found a needle in her room. She knew it was difficult to play 
```
Completion:
```text
One day, a little girl named Lily found a needle in her room. She knew it was difficult to play                                                                                 
```

### tinystories | rhm_best

Prompt:
```text
One day, a little girl named Lily found a needle in her room. She knew it was difficult to play 
```
Completion:
```text
One day, a little girl named Lily found a needle in her room. She knew it was difficult to play                                                                                 
```

### wikitext | gru

Prompt:
```text
Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Bat
```
Completion:
```text
Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Bat                                                                                
```

### wikitext | transformer

Prompt:
```text
Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Bat
```
Completion:
```text
Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Bat                                                                                
```

### wikitext | rhm_base

Prompt:
```text
Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Bat
```
Completion:
```text
Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Bat                                                                                
```

### wikitext | rhm_best

Prompt:
```text
Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Bat
```
Completion:
```text
Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit . Valkyria of the Bat                                                                                
```

### ultrachat | gru

Prompt:
```text
user: These instructions apply to section-based themes (Responsive 6.0+, Retina 4.0+, Parallax 3
```
Completion:
```text
user: These instructions apply to section-based themes (Responsive 6.0+, Retina 4.0+, Parallax 3s s  s s  s s  s s  s s  s s  s s  s s  s s  s s  s s  s s  s s  s s  s s  s s  
```

### ultrachat | transformer

Prompt:
```text
user: These instructions apply to section-based themes (Responsive 6.0+, Retina 4.0+, Parallax 3
```
Completion:
```text
user: These instructions apply to section-based themes (Responsive 6.0+, Retina 4.0+, Parallax 3n t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t t 
```

### ultrachat | rhm_base

Prompt:
```text
user: These instructions apply to section-based themes (Responsive 6.0+, Retina 4.0+, Parallax 3
```
Completion:
```text
user: These instructions apply to section-based themes (Responsive 6.0+, Retina 4.0+, Parallax 3                                                                                
```

### ultrachat | rhm_best

Prompt:
```text
user: These instructions apply to section-based themes (Responsive 6.0+, Retina 4.0+, Parallax 3
```
Completion:
```text
user: These instructions apply to section-based themes (Responsive 6.0+, Retina 4.0+, Parallax 3                                                                                
```
