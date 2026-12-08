> [!note]
> I made a mistake, so these images are misleading. Below, I explain what I did wrong. The test itself is fine, but I left out a few lines of code, which is why the output is garbage. See the `fixes` section below. So, this needs to be check again. The images certainly don’t tell the whole truth. The rest is fine I think. I’m not going to re-upload the images or edit this post again. Let it stay as it is. Please read the "fixes" section before running tests.


<h3>Introduction</h3>

Exercises with `makemore` serve as a warm-up. This isn't strictly an NLP topic. It’s an exercise that helps to see what the network (model) is 
actually learning from the `names.txt` dataset. I was curious about certain parameters, specifically the 200,000 step training loop and wanted to verify 
how this particular setup (training for the first 100k steps at a learning rate of 0.1, followed by another 100k at 0.01) affects the model’s ability to 
predict the next character given a context of 3. While there are other techniques such as monitoring the loss on a test set and early halting training when 
divergence occurs. My focus here is
specifically on `makemore` and this particular setup ( https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb ). 
It’s an attempt to find ways in order to develop / learn more meaningful indicators ( techniques ).

<h4>Test - start - You can skip this. It’s just an introduction.</h4> 

The first file is `Untitled6 - 02-12-2026 - start.ipynb`. The initial cells handle the initialization from `makemore`. Then, in listing [6], we see `ix = torch.randint(0, Xtr.shape[0], (1,))`, which corresponds to a single batch. The first output shown is the log after one step. This includes the context `tensor([[ 0, 14, 25]])` and the target `tensor([1])` the true label from the training data. In listing [7], the network's prediction, `logits.argmax(1)`, yields `tensor([15])`. This is well illustrated by the code in [12]:

```
# Ytr[ix]
# logits.argmax(1)
plt.imshow(F.one_hot(Ytr[ix], num_classes=27).detach().numpy()) # target
plt.show()
plt.imshow(F.one_hot(logits.argmax(1), num_classes=27).detach().numpy()) # network performance ( prediction )
plt.show()
```

In short, the first image shows index 1, the true label from the training data, while the second shows the prediction, index 15. I am also interested in whether the backpropagation signal reaches the corresponding indices in `C`, as shown in listing [15]. Specifically, the `embs` indices are calculated only for the values ​​`tensor([[ 0, 14, 25]])`.
<br /><br />
Finally, there is a look at the state before and after the first step of the training loop. It shows that, in the operation `h = torch.tanh(emb.view(-1, 30) @ W1 + b1) # (32, 200)`, the values ​​are multiplied by the first hidden layer, `W1`. All values for these 3 indexes across all parameters W1 + b1. It is worth noting that `tanh` can stopped the training of the network's higher layers when values ​​become too large for instance, when they grow excessively due to an overly high learning rate. You can observe this by looking at the differences, for example, layer `W2` might continue to learn, while the deeper layers of the network stop doing so. But that’s just a minor detail.
<br /><br />
So, the first file is just an introduction, showing that the entire concept is encapsulated within these lines which, for instance, allows for learning context 3. Simply using `torch.cat()` or `.view()` to concatenate and pass the data along allows the model to learn sequences for this small `names` dataset.

```
ix = torch.randint(0, Xtr.shape[0], (32,))
  
# forward pass
emb = C[Xtr[ix]] # (32, 3, 10)
h = torch.tanh(emb.view(-1, 30) @ W1 + b1) # (32, 200)
logits = h @ W2 + b2 # (32, 27)
```

<h4>Test - 1 - with tanh</h4>

Okay, here is a test designed to provide insight into the predictions. Listing [6] shows a training loop of 100,000 steps with a learning rate (LR) of 0.1, using the *tanh* activation function. Listing [7] presents 100 samples taken after these 100,000 training steps, followed by a few images. And now, we reach the core of the matter: listings [12] through [15]. The image shows the test result.

![dump](https://github.com/KarolDuracz/Machine-Learning/blob/main/8%20-%20micrograd%20exercises%20-%20NLP/1%20-%20exercise%20number%208-1/pic1%20ex8-1%20tanh%20100k.png?raw=true)

Okay, let’s look at what’s happening here. In the left-hand column, after 100,000 steps with a learning rate of 0.1, model generates as shown in listing [14] the "true labels" (i.e., it identifies the unique targets for the sequence `lyn`,  corresponding to the indices `[12, 25, 14]`). You could choose a different sequence, but this is the one I’m interested in. Looking at the left side, in [14], the targets from the training set should align, as you can see, they ought to most frequently consist of characters like 'n', '.', 'e', ​​and so on. These are the true labels. In [15], however, we see the "network's predictions" which are extremely limited consisting of only three characters: 'u', 'h', and '.'. Furthermore, the character '.' which should have a high frequency appears only 8 times.
<br /><br />
That is why, on the right-hand side, I perform "10 rounds" running the sampling process 10 times to gather more precise data on how the model generates output. It’s clear that this is far from the actual targets found in the training data, for instance, where we should see 'n' or '.', we get 'u' instead.
<br /><br />
So, this is the state after 100,000 steps with a learning rate of 0.1. What conclusion can we draw from this? The network is not sufficiently trained?
<br /><br />
Okay, but we can see that, originally, Andrej used a variable learning rate changing it after 100,000 steps and ran the process for a total of 200,000 steps.

```
# update
#lr = lrs[i]
lr = 0.1 if i < 100000 else 0.01
for p in parameters:
p.data += -lr * p.grad
```

I have that hard-coded. Because I split these 2 training rounds into 2 parts of 100k each one using a learning rate (LR) of 0.1, and the other using an LR of 0.01.
<br /><br />
After 200k and second round with 0.01

![dump](https://github.com/KarolDuracz/Machine-Learning/blob/main/8%20-%20micrograd%20exercises%20-%20NLP/1%20-%20exercise%20number%208-1/pic2%20ex8-1%20tanh%20200k.png?raw=true)

For the sample on the right, which takes 10 rounds of sampling with all results aggregated, it is evident that the model has improved. After 200k steps, it will frequently generate characters like `.` or `n`, which aligns with the actual targets from the training set. OK. This is what we get in this base setup https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb . On the left, you can see that 1x is not enough to get a complete picture in this type of test. We need more for example, 10 or even more.

<h4>Test - 2 - only linear</h4>

Test 2 is exactly the same, except it lacks an activation function simply two linear layers. It’s a test to see if there will be any difference, and if so, what that difference might be.
<br /><br />
After 100k steps with a 0.1 learning rate

![dump](https://github.com/KarolDuracz/Machine-Learning/blob/main/8%20-%20micrograd%20exercises%20-%20NLP/1%20-%20exercise%20number%208-1/pic3%20ex8-1%20linear%20100k.png?raw=true)

After 200k steps with amd 0.01 learning rate in second round

![dump](https://github.com/KarolDuracz/Machine-Learning/blob/main/8%20-%20micrograd%20exercises%20-%20NLP/1%20-%20exercise%20number%208-1/pic4%20ex8-1%20linear%20200k.png?raw=true)

In general, after 200k iterations, it’s evident that the network has learned to make reasonably accurate predictions, however, it is heavily focused on `.` character, which can lead to short samples that terminate abruptly with a newline specifically `.` (\n). Lsiting [48] right side, there are 3180 occurrences of `.` and 1578 of `a`, but the counts for `n` and `.` should be roughly equal so that the `multinomial` function generates appropriate sample indices. Not bad, but also not good. It actually learns more correctly when using `tanh`.

<table>
<tr>
	<td>first 100k with/ 0.1</td>	<td>next 100k with 0.01</td>
</tr>
<tr>
	<td>test 1 - pic1 ex8-1 tanh 100k.png - with tanh</td>	<td>test 1 - pic2 ex8-1 tanh 200k.png - with tanh</td>	
</tr>
	<tr>
	<td>test 2 - pic3 ex8-1 linear 100k.png - linear only</td>	<td>test 2 - pic4 ex8-1 linear 200k.png - linear only</td> 	
</tr>
</table>

<h4>Summary</h4>

Okay, nothing particularly interesting, really. But I was curious whether it’s possible to simply measure the computations and compare them. Since the sampling loop looks like this:

```
# sample from the model
g = torch.Generator().manual_seed(2147483647 + 10)
h = None
for _ in range(100):

out = []
context = [0] * block_size # initialize with all ...
while True:
emb = C[torch.tensor([context])] # (1,block_size,d)
h = emb.view(1, -1) @ W1 + b1
logits = h @ W2 + b2
probs = F.softmax(logits, dim=1)
ix = torch.multinomial(probs, num_samples=1, generator=g).item()
context = context[1:] + [ix]
out.append(ix)
if ix == 0:
break

print(''.join(itos[i] for i in out))
```

I wondered if it might be possible to extract data from these computations specifically:

```
emb = C[torch.tensor([context])] # (1,block_size,d)
h = emb.view(1, -1) @ W1 + b1
logits = h @ W2 + b2
```

...and use that to derive statistics comparing the model's predictions against the true labels. <b>Because looking at the samples alone doesn't reveal how well the model covers the data</b>
<br /><br />
Right, that’s why I uploaded the file `Untitled6 - 02-12-2026 - start.ipynb` as the starting point for this exercise, it shows that you don’t need to perform any silly tests. It’s just linear operations and an activation function. That's it. That’s all that’s required. I need more focus on that type of tests. But then, how do you verify it? I was also curious about where that figure of 200,000 steps came from.
<br /><br />
In general, I could have run more tests or tried different hidden layer configurations for instance, by creating a bottleneck or expanding the layers, but that’s not what this is about. This is just a simple verification. It might not work on the `tiny Shakespeare` dataset, where the context length is greater. Perhaps that’s worth checking, too. The situation is likely different with transformer architectures, It seems that this is, in a way, an attempt to understand the model and structure of the text, a text's model. This is more advanced, but it also includes an MLP block.

<h4>References</h4>
1. https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt

<br /><br />
// 02-12-2026
<br /><br />

<h4>Next steps - normalization techniques</h4>

So this is the demo from video number 2 (https://www.youtube.com/watch?v=TCH_1BHY58I&pp=0gcJCagIAYcqIYzv), Next step in makemore series is "Building makemore Part 3: Activations & Gradients, BatchNorm" (https://www.youtube.com/watch?v=P6sfmUTpUmc) that is, normalization techniques. Original GPT-2 also used some techniques to normalize https://github.com/openai/gpt-2/blob/master/src/model.py#L128 norm function in https://github.com/openai/gpt-2/blob/master/src/model.py#L28 And so on. I've skipped that in this test. In `nanoGPT` https://github.com/karpathy/nanoGPT/blob/master/model.py#L105 we see that `x` passes through `self.ln_2(x)`, which is `F.layer_norm` https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html#torch.nn.LayerNorm . But that is a different type of test. In that 8-1 example, my goal was to follow the basics, and to understand something. Of course, I could add normalization layers and compare the results, but that is not the point here right now.
<br /><br />
// 04-12-2026

<h4>Fixes</h4>

I forgot to include the code that updates the `context` and the `generator` within the sample generation logic. Specifically, listings [13] and [26] in the test 1, using `tanh` , need to be fixed, as they currently produce garbage output. The issue is that the line `emb = C[torch.tensor([context])] # (1,block_size,d)` relies on a `context` variable that isn't actually defined, in that cell it was somehow populated elsewhere in my file during the sampling process, which is why it happened to produce something sensible. I simply neglected to include those lines. It should look something like this:

```
true_labels = {}
predicted_labels = {}

g = torch.Generator().manual_seed(2147483647 + 10)
h = None

for round in range(3):
    step = 0

    out = []
    context = [0] * block_size # initialize with all ...
    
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


// 08-12-2026
