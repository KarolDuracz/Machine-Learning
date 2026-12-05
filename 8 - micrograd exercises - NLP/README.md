<h3>Description of exercises</h3>

<b>1 - exercise number 8-1 </b> - A demo concerning `makemore`, focused on verifying what the model is actually learning and what kind of predictions it generates. How does this compare to the actual labels from the training data?
<br /><br />
<b>2 - exercise number 8-2 </b> - Following and analyzing what has already been invented. Ex 8-1 provides a good starting point for moving on to, for example, the self-attention mechanism. Andrej explains this well in [https://www.youtube.com/watch?v=kCc8FmEb1nY], starting at `00:42:13`. It’s an interesting solution. But I could check that at any moment, since it’s already been invented. So I’ll skip it for now. Another thing I’ve left out is normalization techniques. It would certainly be great to show this on large picture, each layer both before and after normalization, to see how it helps control the gradients. But that’s something you can easily look into yourself, without include it here. (...) Although I think it’s worth adding a self-attention test to 8-1 ex, specifically for comparison, to summarize. (TODO)

<br /><br />

<hr>

Notes moved to `notes.md`


<h3>References</h3>

1. https://web.stanford.edu/~jurafsky/slp3/3.pdf - Speech and Language Processing. Daniel Jurafsky & James H. Martin. ( N-gram Language Models ) - In my opinion it is worth having it here, because small MLP, especially like `makemore` with names dataset, builds n-grams. The concept of n-grams for example for context 3 is easy to understand. It was shown in `EurekaLabs` but the repo is not public.
