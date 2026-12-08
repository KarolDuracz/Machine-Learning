I forgot to include the code that updates the `context` and the `generator` within the sample generation logic. Specifically, listings [13] and [26] in the test 1, using `tanh` , need to be fixed, as they currently produce garbage output. The issue is that the line `emb = C[torch.tensor([context])] # (1,block_size,d)` relies on a `context` variable that isn't actually defined, in that cell it was somehow populated elsewhere in my file during the sampling process, which is why it happened to produce something sensible. I simply neglected to include those lines. It should look something like this:

```
true_labels = {}
predicted_labels = {}

g = torch.Generator().manual_seed(2147483647 + 10)
h = None

for round in range(3):
    step = 0

    context = [0] * block_size
    
    context[0] = stoi['l']
    context[1] = stoi['y']
    context[2] = stoi['n']
    
    for s in Xtr[:]:
        if ((s == torch.tensor([[ 12,  25,  14]])).all()): # default is 0, 0, 0
            #print(step, s, Ytr[step]) # true
            tl = Ytr[step].item()
            true_labels[tl] = true_labels.get(tl, 0) + 1
            
            # predictions
            emb = C[torch.tensor([context])] # (1,block_size,d)
            #print(torch.tensor([context]))
            #print(emb)
            h = torch.tanh(emb.view(1, -1) @ W1 + b1)
            logits = h @ W2 + b2
            #print(logits.std())
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(probs, num_samples=1, replacement=True, generator=g).item()
            pl = ix
            #print(ix)
            
            predicted_labels[pl] = predicted_labels.get(pl, 0) + 1
        step +=1

    # count rounds
    print(round)
```

The code that generates samples in a loop works correctly. For the context `lyn`, it produces sensible predictions such as `n` and `.` even after 100,000 iterations. However, when I tried running the code again just now, something didn't seem right in those specific lines [13], [26]. The same for test2. Uncomment, `#print(torch.tensor([context]))` for the context `lyn` should correspond to what is found at indices `C[12], C[25], C[14]`. In that case, the predictions are correct for this context.
