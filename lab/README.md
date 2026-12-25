# The lab

> This is a copy from [Golang-Development-Project](https://github.com/gav4you/Golang-Development-Project/tree/b08c1e3a11dd64f2be4a9dc913b91beda7d062d3/lab) (commit b08c1e3, licence MPL-2.0).
> All our projects have the same, so change it in [the first lab](https://github.com/gav4you/Golang-Development-Project/tree/main/lab), which copies it
> again. The [board](QUESTIONS.md) and the [experiments](experiments) belong to this project.

This is how our projects find out what is true about a problem, and whether what they build is any good.
All of them have this handbook, and each has a board of its own.

A good scientist tries to prove their own idea wrong before somebody else does. Everything here
follows from that.

| | |
|---|---|
| [QUESTIONS.md](QUESTIONS.md) | The board: what we trust, what we want to know, what comes next, and what has been answered |
| [experiments](experiments) | One folder for each experiment, with its record, its programs and its result. One command repeats it |
| [lab.yml](../.github/workflows/lab.yml) | What GitHub checks and repeats by itself |

**In this page:** [the questions](#1-the-questions), [creating](#2-creating), [testing](#3-testing),
[the rules](#4-the-rules), [the pipelines](#5-the-pipelines),
[the order of operations](#6-the-order-of-operations), [commands](#7-commands),
[one lab for all projects](#8-one-lab-for-all-projects).

## 1. The questions

Thirteen questions decide whether something is worth using. A question counts as answered when the
thing in the last column exists, and not before.

| | Is it worth making? | Answered when |
|---|---|---|
| 1 | Who has this problem, and what does it cost them? | We can point to them, and have measured the cost ourselves |
| 2 | What do they use today, and how good is that? | The best existing way has gone through the same test as ours |
| 3 | What is the smallest thing that would already help? | One real program or page uses it |
| 4 | Which result would make us stop? | It was written down before the first test |
| | **Is it right?** | |
| 5 | Does it give the same answer as something that we trust and didn't make? | A program compares the two, and notices a mistake that we plant |
| 6 | When it can't give the right answer, does it say so? | Every known limit ends in a clear message, and none in a wrong answer |
| | **Does it always work?** | |
| 7 | How often does it fail? | We know how many runs in a row had no failure, see [what 100% means](#what-100-means) |
| 8 | What happens when something around it breaks? | We broke it on purpose: a slow or lost connection, two clicks at once, a closed tab, a new release, a full disk. No work is lost, and people are told within five seconds |
| | **Is it better?** | |
| 9 | Where is it better, and where is it worse? | Both are measured on the same page or program and the same computer, for the whole visit, and published |
| 10 | How far does it go? | We made it bigger until it stopped working, and its documentation says where that is |
| | **Can others rely on it?** | |
| 11 | Can a stranger use it? | Somebody who didn't build it made something with only its documentation |
| 12 | Can a stranger repeat our results? | One command does it, on a computer that has never seen the project |
| 13 | What will break it next year? | It runs every week with the newest versions of what it needs, such as Go and the browsers |

The [board](QUESTIONS.md) says which of them are answered.

## 2. Creating

An experiment answers one question. It has ten steps:

| Step | As an example, [EXP-051](https://github.com/gav4you/Golang-Development-Project/blob/b08c1e3a11dd64f2be4a9dc913b91beda7d062d3/lab/experiments/EXP-051-start-up-order) |
|---|---|
| 1. **Ask** one question that can have an answer you won't like | Does Go Web start packages in the same order as Go? |
| 2. **Look it up.** Somebody may know already. Read the specification, the source and the earlier experiments | Go's specification has a rule. The source of Go's linker has another one |
| 3. **Predict.** Write down what you expect and what would change your mind, before the first run | On 18 December 2026 our [notebook](https://github.com/gav4you/Golang-Development-Project/blob/b08c1e3a11dd64f2be4a9dc913b91beda7d062d3/research/web-platform/live-notebook-2026-12-21.txt) had written down what each rule predicts, and that they disagree |
| 4. **Build** the smallest test that can prove you wrong | Seven programs of a few lines each |
| 5. **Compare** with something that you trust, and add a case whose result you know | Go itself, and a page for which only one order is possible |
| 6. **Try to break it**, with hard cases and with random ones | Five random programs with 200 packages each |
| 7. **Repeat it** on other systems and with other versions | Linux, Windows and Mac, and five versions of Go |
| 8. **Decide**: keep it, change it or drop it. Say what the test doesn't show | Go follows the linker's rule. Go Web gave another answer for 9 of 11 pages, and refuses them since its repair |
| 9. **Leave a check behind** that runs without you | The experiment runs every week, with the newest Go |
| 10. **Ask the next question** | How much ordinary Go does Go Web accept, and is all of that right? |

**From an experiment to a tool.** An experiment's code is made to be thrown away, and stays in its
folder. A tool gets a repository of its own, with its own documentation, tests, licence and
[lab](#8-one-lab-for-all-projects). It starts with the smallest version that helps one real
program. After that, every new ability is one change that brings three things: the comparison with
what we trust, a list of what it refuses, and what it costs in bytes and time.

**How a tool gets better.** Every project has a few numbers that say how good it is, and its board names
them. For Go Web they are the wrong answers that we know, how much ordinary Go it refuses, how often a
check fails, and the bytes and the time until the first click works. Every version is measured in the
same test as the one before. A number may only get worse if the change says so, and why that's worth it.

## 3. Testing

**What we trust.** Every project names something that it didn't make and that decides what is right. For
Go Web, which turns Go into JavaScript, it's Go itself: the same code runs in both, and the answers have
to be equal. For npmgo, which has npm packages in Go, it's the original package in Node.js. For
Image-Engine, which turns the picture of a website into a website, it's the picture. The board says what
it is, and which mistake every test has to notice.

**When something fails,** keep the output, and find the smallest program that still shows it. Then find
the cause, repair it, and leave that program behind as a check. Look for others of the same kind, too:
on the day on which EXP-051 found one mistake in Go Web, reading its code showed 25 more.

**How sure we are.** Every record says how good its evidence is, and claims no more than that:

| Level | What we have | What we may say |
|---|---|---|
| 0 | An idea | We think so |
| 1 | A model or a calculation | It should |
| 2 | A run of the real thing | It did, here |
| 3 | The same on other systems, and with cases that we hadn't seen | It does |
| 4 | The same on the phones, computers and connections that people have | It does for people |
| 5 | People use it, and we notice when it breaks | It still does |

### What 100% means

Go Web has to be 100% right and 100% reliable. No number of tests can prove that, so the lab says
exactly what the words stand for, in every project:

- **Right:** it always gives the same answer as what we trust, or refuses with a reason. As long as
  we know one wrong answer without a message, it isn't 100%.
- **Reliable:** one failure in any run is a failure, and there is no second try. A run without a
  failure shows only as much as the number of runs allows:

| Runs in a row without a failure | It can still fail this often (95% confidence) |
|---|---|
| 3 | 63 of 100 times |
| 40 | 7 of 100 times |
| 300 | 1 of 100 times |
| 3,000 | 1 of 1,000 times |
| 30,000 | 1 of 10,000 times |

Three runs are enough for a calculation that gives the same result every time. For what can fail now
and then, such as a page in a browser, the lab asks for 300 before a release.

## 4. The rules

| Rule | What taught us |
|---|---|
| 1. **Predict before the first run.** Afterwards, every result looks expected | On 18 December the notebook wrote down what two rules say about the order in which Go starts packages. A week later, one run of Go settled it ([EXP-051](https://github.com/gav4you/Golang-Development-Project/blob/b08c1e3a11dd64f2be4a9dc913b91beda7d062d3/lab/experiments/EXP-051-start-up-order)) |
| 2. **A model is not evidence** | The notebook had no Go that day. Two of its kits, D13-002D and D13-002E, were built on a model of the first rule, and Go follows the second one |
| 3. **Every test needs a case that has to fail** | In EXP-033, a check of sound against picture passed all eight damaged clips, because both had the same damage |
| 4. **Test with cases that you didn't build with**, hard ones and random ones | EXP-009: a repair without a flaw for one camera had flaws in 24 of 36 pictures from another. EXP-018: 20,000 random numbers found no mistake, and 1,720 chosen ones found 456 |
| 5. **One failure is a failure.** Find the cause before the next run | Until 25 December, a browser check of Go Web could pass on its second try |
| 6. **Report the worst case, not the average** | EXP-012: sound that starts 80 ms late and ends 80 ms early is perfect on average. EXP-019: 120 of 120 requests were answered, and 44 of them had left at least 100 ms late |
| 7. **Measure the whole visit** | D13-001: two versions opened with the same 3,125 bytes. One of them then fetched 280,530 more in the background |
| 8. **Check the measuring instrument first** | EXP-043: one of two decoders moved every sound by 21 ms |
| 9. **Measure speed on more than one computer**, while it does nothing else, many times and in different orders | EXP-029: one of two ways to draw a landscape was faster in 6 of 6 rounds. When the lab repeated it ([EXP-050](https://github.com/gav4you/Golang-Development-Project/blob/b08c1e3a11dd64f2be4a9dc913b91beda7d062d3/lab/experiments/EXP-050-repeat-the-archive)), it was in 6 of 6 on one computer and in 10 of 18 on another |
| 10. **Refuse rather than guess** | EXP-051: with Go Web, 9 of 11 small pages gave another answer than with Go, and nobody was told. Now they are refused |
| 11. **Write down everything that the result depends on**, and take it from a place that keeps it | EXP-014 didn't name its Hebrew font, so 924 widths of words come out 1 or 2 pixels different today |
| 12. **Never change what is archived.** Add a correction with its date, and keep the failed runs | Private links were taken out of two old files, and five kits stopped working |
| 13. **Keep private things out**: keys, addresses, names of private computers, other people's data | Our repositories are public, and an old version of a file stays readable |

The experiments before EXP-050, and those with D13, are in the
[archive](https://github.com/gav4you/Golang-Development-Project/blob/b08c1e3a11dd64f2be4a9dc913b91beda7d062d3/archives/kits) of Golang-Development-Project.

## 5. The pipelines

| When | What runs | Where |
|---|---|---|
| The lab changes | The records are complete, their links work, and every experiment that changed gives its recorded result, on each system that it names | [lab.yml](../.github/workflows/lab.yml) |
| A project changes | Its own tests: Go tests, real browsers, sizes, and the comparison with what we trust | The project's own workflow |
| Every Monday | The experiments that say "every week", with the newest version of Go | lab.yml |
| Somebody wants to know | Any experiment, as many times as they like: *Actions*, *Lab*, *Run workflow* | lab.yml |
| GitHub's computers aren't enough | What needs a phone, a graphics card, a 4K or 8K screen, or sound | By hand, on a real device |

A result from a real device needs its model, the versions of its system and browser, charger or
battery, the connection, what you did and what happened. It doesn't need names, accounts or
addresses.

An idea goes this way: a question on the board, a folder with a prediction, a pull request, the
checks, a review, and then the weekly runs. Nothing merges by itself. The owner of the repository
does that.

## 6. The order of operations

Every project goes through seven gates:

| Gate | Questions | Passed when |
|---|---|---|
| 1. The problem is real | 1 to 4 | One page says who has it, what it costs, what exists, and what would make us stop |
| 2. It is right | 5, 6 | No known wrong answer without a message, also for programs that we didn't write for it |
| 3. It is reliable | 7, 8 | 300 runs in a row without a failure on every system, and every accident on the list ends well |
| 4. It is better | 9, 10 | It wins against the best existing way in what it's for, and says where it loses |
| 5. It works on real devices | Level 4 | Measured on what its users have. For a website that's a cheap Android phone, an iPhone, a Mac and a computer with a graphics card |
| 6. Others can use it | 11, 12 | It's published, and somebody who didn't build it made something with it |
| 7. It is watched | 13 | It runs every week with the newest versions, and somebody repairs what breaks |

- **What comes first:** the question that could stop the project, and of these the one with the
  cheapest test.
- **When something fails,** the project goes back to the gate of that question, however far it was.
- **A project is ready** when it has passed gates 1 to 4, and every question that the board has for it is
  answered. From then on the next one can start beside it.
- **Some questions need more than GitHub's computers:** a real device, a person who didn't build the
  project, or the owner. The board marks them and says what to do, so that nobody waits without
  knowing for whom.
- **A day in the lab:** first what is broken, then what waits for a review, then the next question on
  the board. At the end the board is up to date.

## 7. Commands

With Go 1.26 or newer, in this folder:

```sh
go run . check                      # are the records complete, and do their links work?
go run . run EXP-051                # repeat an experiment on this computer
go run . run -n 300 EXP-051         # repeat it 300 times, and say what that shows
go run . new NAME "QUESTION?"       # start an experiment
```

Experiments have the letters of their project, such as NPM-001 in npmgo. Those with EXP are in
[Golang-Development-Project](https://github.com/gav4you/Golang-Development-Project), where the lab began.

No Go at hand? [Ask the lab a question, or tell us what you found](https://github.com/gav4you/Golang-Development-Project/issues/new/choose).

## 8. One lab for all projects

Every project has its own repository, and each of them has a folder `lab`:

| | Whose is it? |
|---|---|
| This handbook, the template for experiments, the program behind the commands, `lab.yml`, and a [note](../.claude/rules/lab.md) that tells Claude Code about the lab | The same everywhere. They change in [Golang-Development-Project](https://github.com/gav4you/Golang-Development-Project/tree/main/lab) only |
| The board and the experiments | The project's own |

There, `go run . copy ../../npmgo` gives the repository in that folder the newest version, for a pull
request. A new project also needs three letters for its experiments, as in
`go run . copy ../../npmgo NPM`, and gets a board with the thirteen questions to fill in. With `copy -folder`
nothing outside the folder `lab` changes. GitHub doesn't check or repeat anything there then.
