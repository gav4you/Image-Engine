# The board

What we want to know about Image-Engine, which turns the picture of a website into a page. The question
that could stop it comes first, and of these the one with the cheapest test. The [handbook](README.md)
says how a question becomes an experiment.

The generator isn't on `main` yet. It's in [pull request 3](https://github.com/gav4you/Image-Engine/pull/3),
and the numbers here are from its
[description](https://github.com/gav4you/Image-Engine/blob/c36c56a7a7fd68fe44fafb573e32549f4b4b8b1e/generator/README.md) and its
[newest notes](https://github.com/gav4you/Image-Engine/blob/c36c56a7a7fd68fe44fafb573e32549f4b4b8b1e/generator/HANDOFF.md),
both of 21 December 2026.

- [What we trust](#what-we-trust)
- [Where it stands](#where-it-stands)
- [Next](#next)
- [Answered](#answered)

## What we trust

| | |
|---|---|
| **This decides what is right** | The picture itself. Chrome draws the page, and a program compares the two: the colours, and the words that a text reader finds in both |
| **This has to fail** | A page with a mistake that we planted, such as a word in the wrong place or a card that is missing. Nobody has tried that yet: Q-02 |
| **This says how good it is** | The average difference of the colours (from 0 to 255), how many of the picture's words are found again, how much of the page is still an image, its size, and how long it takes |

## Where it stands

It is **ready** when it has passed gates 1 to 4, and every question in this table and in the
[next one](#next) is answered. The gates and the thirteen questions are those of the
[handbook](README.md#6-the-order-of-operations).

On 25 December 2026, **none of the thirteen is answered and six are partly.** The generator does well on
the four dashboards that it was built with. They look alike, and we know of no other website that it was
tried with.

| Gate | Question | Answered? | Known so far | What is missing |
|---|---|---|---|---|
| 1. The problem is real | 1. Who has this problem, and what does it cost them? | Partly | We had it ourselves. Two of the dashboards were first made by hand, in 25 and 5 versions, and a text reader found only 48 and 32% of the picture's words in them | What it costs others |
| | 2. What do they use today, and how good is that? | No | A person who builds the page, or a tool that asks a language model, such as [screenshot-to-code](https://github.com/abi/screenshot-to-code) | The same pictures through one of these tools: Q-03 |
| | 3. What is the smallest thing that would already help? | No | Four pages exist. The owner hasn't reviewed them, and no website uses one | One page in use: Q-08 |
| | 4. Which result would make us stop? | No | | Q-01 and Q-03 have to say it before they start |
| 2. It is right | 5. Does it give the same answer as something that we trust? | Partly | On the four dashboards, the colours differ by 3.6 to 5.1 of 255 on average, and 91 to 97% of the words are found again. Two of them were held back at first, but were looked at for later decisions | Pictures that it has never seen (Q-01), and pages whose right answer is known exactly (Q-04) |
| | 6. When it can't give the right answer, does it say so? | Partly | Its run fails if one of the four pages misses a limit, and a report lists the words that it left out. But an icon can become the word "all", and nobody is told | A message for every known failure, and for a picture that isn't 1536 × 864 |
| 3. It is reliable | 7. How often does it fail? | No | The same picture gives the same page, byte for byte, on two computers | How many of 100 pictures miss the limits: Q-04 |
| | 8. What happens when something around it breaks? | No | | A damaged or very large picture, a missing font, and a Chrome that stops |
| 4. It is better | 9. Where is it better, and where is it worse? | Partly | It comes about five times closer to the picture than the two pages made by hand. It's worse in this: about 30% of a page is still an image, against 7 and 23% by hand, and every word has a fixed place | The same for other tools: Q-03 |
| | 10. How far does it go? | Partly | Only one size, 1536 × 864, and no phones. It reads English, and no Hebrew. A page takes 32 to 40 seconds, and has about 0.9 MB | Other sizes (Q-05) and Hebrew (Q-06) |
| 5. It works on real devices | | No | Only Chrome on Linux has shown its pages | Safari, Firefox and phones: Q-05 |
| 6. Others can use it | 11. Can a stranger use it? | No | Its description has the commands. It needs Python, Chrome and Tesseract | Q-09 |
| | 12. Can a stranger repeat our results? | Partly | GitHub makes the four pages again for every pull request, with the same scores as here | The generator on `main` |
| 7. It is watched | 13. What will break it next year? | No | It runs only when a pull request changes | Every week with the newest versions: Q-07 |

## Next

| | Question | How we find out | What it needs |
|---|---|---|---|
| Q-01 | Does it work on pictures that it has never seen? | [examples](../examples) has 13 pages of two other websites: six pictures in `epic-fury/Visual Asthetic Guide`, and seven in `seven-shepherds/docs/website-pages`. Many are dark or have text on a photograph, and their letters have serifs. How many stay within the limits of the four dashboards: a colour difference of at most 10, at least 75% of the words, and at most 40% image? | Nothing |
| Q-02 | Does its score notice a mistake? | Plant one at a time in a finished page: a word that is 10 pixels off, a missing card, another word, a wrong colour. Which of them does the score miss? | Nothing |
| Q-03 | Is it better than the other ways to get a page from a picture, and which result would make us stop? | The same pictures through a tool that asks a language model, measured in the same way, and what a person has to repair afterwards | **The owner**, because a language model costs money |
| Q-04 | How often does it fail on ordinary pages? | Take 100 pages whose code we have, make a picture of each, and turn it back into a page. Then compare the two word for word. That needs no text reader, which can be wrong itself | Nothing |
| Q-05 | Do its pages work in other sizes and browsers? | Open them in Chrome, Firefox and Safari, from 360 to 1920 pixels wide, and then on real devices | **An Android phone and an iPhone** |
| Q-06 | Can it read Hebrew? | Pages with Hebrew words that we know, and Tesseract's model for Hebrew | **The owner** says whether it has to |
| Q-07 | Do new versions of Chrome and Tesseract change its pages? | The four dashboards every Monday with the newest versions, and their scores next to those of the week before | Nothing |
| Q-08 | Does a website use one of its pages? | Put one in place of a page that exists | **The owner** chooses the page and reviews it |
| Q-09 | Can a stranger use it? | They turn a picture of their own into a page with nothing but the description, and write down where they got stuck | **A person** who didn't build it |
| Q-10 | Should text on a photograph stay in the picture? | As real text it can be read and searched, but the photograph behind it gets smeared. With one heading left in the picture, that page's colour difference was 0.34 smaller | **The owner** decides |

Under "What it needs" stands in bold what GitHub's computers can't do: a real device, a person who didn't
build the project, or the owner. Numbers are never used again.

## Answered

Nothing yet.
