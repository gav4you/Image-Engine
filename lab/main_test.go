package main

import (
	"encoding/json"
	"io"
	"math"
	"os"
	"strings"
	"testing"
	"testing/fstest"
)

// good is a small lab without a mistake.
func good() map[string]string {
	return map[string]string{
		"lab/QUESTIONS.md": "| Q-01 | Is it so? |\n| Q-02 | And then? |\n\nEXP-050 and EXP-051 answered something. See [one](experiments/EXP-050-one).\n",
		"lab/experiments/EXP-050-one/README.md": `# EXP-050 Is it so?

| | |
|---|---|
| **Question** | Is it so? |
| **Answer** | Yes |
| **Evidence** | Level 2: one run on Linux |
| **Decision** | Keep it |
| **Repeat it** | ` + "`go version`" + ` on Linux and Windows, every week |
| **Date** | 25 December 2026 |
| **Next** | Q-02 |

## Prediction

Yes.

## Test

Look at the [board](../../QUESTIONS.md#next) and the [license](../../../LICENSE), or [elsewhere](https://go.dev/).

## Result

It is.

## What this doesn't show

Everything else.
`,
		"lab/experiments/EXP-051-two/README.md": "# EXP-051 And then?\n\n| **Question** | And then? |\n| **Answer** | Open |\n| **Repeat it** | `bash run.sh` on Mac |\n| **Date** | 1 January 2027 |\n\n## Prediction\n\nNothing.\n\n## Test\n\nWait.\n",
		template:                                "# EXP-000 QUESTION\n",
		"LICENSE":                               "MPL",
	}
}

func repository(files map[string]string) fstest.MapFS {
	repo := fstest.MapFS{}
	for name, text := range files {
		repo[name] = &fstest.MapFile{Data: []byte(text)}
	}
	return repo
}

func TestCheck(t *testing.T) {
	const one, two = "lab/experiments/EXP-050-one/README.md", "lab/experiments/EXP-051-two/README.md"
	tests := []struct {
		file, old, new string
		want           string // a part of the only problem
	}{
		{one, "", "", ""},
		{one, "\n", "\r\n", ""},
		{one, "# EXP-050 Is", "# Is", "the first line"},
		{one, "| **Decision** | Keep it |\n", "", `a row "Decision"`},
		{one, "| Keep it |", "| … What do we keep? |", `a row "Decision"`},
		{one, "Level 2: one", "One", "has to start with a level"},
		{one, "Level 2: one", "Level 6: one", "has to start with a level"},
		{one, "`go version`", "go version", "needs a command"},
		{one, "Linux and Windows", "my computer", "needs a command in backquotes, and Linux, Windows, Mac or ARM"},
		{one, "Linux and Windows", "ARM", ""},
		{one, "25 December 2026", "2026-12-25", "the date"},
		{one, "| Q-02 |", "| Q-03 |", "no question Q-03"},
		{one, "## What this doesn't show\n\nEverything else.\n", "", `a section "What this doesn't show"`},
		{one, "It is.", "", `a section "Result"`},
		{one, "It is.", "… What came out?", `a section "Result"`},
		{one, "../../QUESTIONS.md#next", "../QUESTIONS.md", "../QUESTIONS.md leads nowhere"},
		{one, "../LICENSE", "../LICENCE", "LICENCE leads nowhere"},
		{two, "Nothing.", "", `a section "Prediction"`},
		{two, "| Open |", "| Later |", `a row "Evidence"`},
		{board, "| Q-02 |", "| Q-01 |", "Q-01 is there twice"},
		{board, "EXP-051", "EXP-052", "there is no experiment EXP-052"},
		{board, "EXP-051", "one more", "doesn't mention it"},
		{board, "answered", "answered what EXP-049 asked,", ""}, // from before the lab
		{board, "answered", "answered what NPM-001 asked,", ""}, // another project's
	}
	for _, test := range tests {
		files := good()
		if test.old != "" && !strings.Contains(files[test.file], test.old) {
			t.Fatalf("%s doesn't contain %q", test.file, test.old)
		}
		files[test.file] = strings.ReplaceAll(files[test.file], test.old, test.new)
		problems, err := check(repository(files))
		if err != nil {
			t.Fatal(err)
		}
		all := strings.Join(problems, "\n")
		if (test.want == "") != (all == "") || !strings.Contains(all, test.want) {
			t.Errorf("%q instead of %q:\ngot  %q\nwant %q", test.new, test.old, all, test.want)
		}
	}
}

func TestNumbers(t *testing.T) {
	files := good()
	files["lab/experiments/EXP-050-other/README.md"] = files["lab/experiments/EXP-050-one/README.md"]
	problems, err := check(repository(files))
	if err != nil || len(problems) != 1 || !strings.Contains(problems[0], "the same number") {
		t.Errorf("twice: %q, %v", problems, err)
	}
	files = good()
	files[template] = "# NPM-000 QUESTION\n"
	if _, err := check(repository(files)); err == nil || !strings.Contains(err.Error(), "is like NPM-051-start-up-order") {
		t.Errorf("another project's experiments: %v", err)
	}
}

// A project's lab begins without experiments. Its files are those of the first lab, and the links to what only
// the first lab has lead there.
func TestCopy(t *testing.T) {
	first := good()
	first[handbook] = "# The lab\n\nSee [the board](QUESTIONS.md#next), [EXP-050](experiments/EXP-050-one), [why](../research/why.md#so), [below](#below).\n"
	first[newBoard] = "| Q-01 | … |\n"
	files := []string{"lab/go.mod", "lab/main.go", workflow}
	for _, file := range append(files, reminder) {
		first[file] = "text of " + file + "\n"
	}
	first[handbook] += "\n[There](../" + workflow + ") or [not](../" + reminder + ").\n"
	files = append(files, handbook, template)
	dir := t.TempDir()
	if err := os.MkdirAll(dir+"/lab", 0o777); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dir+"/lab/old.go", nil, 0o666); err != nil {
		t.Fatal(err)
	}
	read := func(file string) string {
		text, err := os.ReadFile(dir + "/" + file)
		if err != nil {
			t.Error(err)
		}
		return string(text)
	}
	for _, commit := range []string{"0123456789", "abcdefghij"} {
		if err := copyLab(repository(first), files, dir, "NPM", commit); err != nil {
			t.Fatal(err)
		}
		for _, want := range []string{
			"# The lab\n\n> This is a copy from [Golang-Development-Project](" + home + "/tree/" + commit + "/lab) (commit " + commit[:7] + ",",
			"[the board](QUESTIONS.md#next), [EXP-050](" + home + "/blob/" + commit + "/lab/experiments/EXP-050-one)",
			"[why](" + home + "/blob/" + commit + "/research/why.md#so), [below](#below).",
			"[There](../" + workflow + ") or [not](" + home + "/blob/" + commit + "/" + reminder + ").",
		} {
			if !strings.Contains(read(handbook), want) {
				t.Errorf("the handbook doesn't contain %q:\n%s", want, read(handbook))
			}
		}
		if read(template) != "# NPM-000 QUESTION\n" || read(workflow) != first[workflow] {
			t.Error("another template or workflow")
		}
		if _, err := os.Stat(dir + "/lab/old.go"); err == nil {
			t.Error("an old part of the program is still there")
		}
		if problems, err := check(os.DirFS(dir)); err != nil || len(problems) > 0 {
			t.Errorf("%q, %v", problems, err)
		}
		if commit[0] == '0' {
			first[newBoard] = "| Q-01 | The next copy must not write this |\n"
		} else if read(board) != "| Q-01 | … |\n" {
			t.Errorf("the board is a new one: %s", read(board))
		}
	}
}

// The lab itself has no problems, and its template has a place for everything that a record needs.
func TestThisLab(t *testing.T) {
	problems, err := check(os.DirFS(".."))
	if err != nil || len(problems) > 0 {
		t.Errorf("%s, %v", strings.Join(problems, "\n"), err)
	}
	text, err := os.ReadFile("experiments/TEMPLATE.md")
	if err != nil {
		t.Fatal(err)
	}
	r := record{folder: string(text[2:9]) + "-template", text: plain(text), rows: map[string]string{}}
	for _, row := range tableRow.FindAllStringSubmatch(r.text, -1) {
		r.rows[row[1]] = row[2]
	}
	if problems := r.problems(nil); len(problems) != 3 { // the date, the prediction and the test
		t.Errorf("a new record has these problems: %q", problems)
	}
}

func TestPlan(t *testing.T) {
	all, err := records(repository(good()))
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		wanted func(record) bool
		want   string
	}{
		{record.weekly, `[{"experiment":"EXP-050","system":"Linux","machine":"ubuntu-latest"},{"experiment":"EXP-050","system":"Windows","machine":"windows-latest"}]`},
		{touched([]string{"README.md", "lab/experiments/EXP-050-one/main.go"}), `[{"experiment":"EXP-050","system":"Linux","machine":"ubuntu-latest"},{"experiment":"EXP-050","system":"Windows","machine":"windows-latest"}]`},
		{touched([]string{"lab/README.md", "lab/experiments/EXP-050-one-more/main.go"}), `[]`},
		{touched([]string{"lab/experiments/EXP-051-two/main.go"}), `[]`}, // it is still open
		{func(r record) bool { return r.id() == "EXP-051" }, `[{"experiment":"EXP-051","system":"Mac","machine":"macos-26-intel"}]`},
	} {
		if got, _ := json.Marshal(plan(all, test.wanted)); string(got) != test.want {
			t.Errorf("got %s, want %s", got, test.want)
		}
	}
}

func TestRepeat(t *testing.T) {
	r := record{folder: "EXP-050-one", rows: map[string]string{"Repeat it": "`go version` on Linux"}}
	var out strings.Builder
	if err := repeat(&out, r, ".", 3); err != nil || !strings.Contains(out.String(), "3 of 3 runs") || !strings.Contains(out.String(), "less than 63%") {
		t.Errorf("%v\n%s", err, out.String())
	}
	r.rows["Repeat it"] = "`go tool there-is-no-such-tool` on Linux"
	if err := repeat(io.Discard, r, ".", 2); err == nil || !strings.HasPrefix(err.Error(), "2 of 2 runs failed") {
		t.Errorf("a command that fails: %v", err)
	}
}

// The handbook has these numbers in a table.
func TestBound(t *testing.T) {
	for runs, want := range map[int]float64{1: 0.95, 3: 0.632, 40: 0.0722, 300: 0.00994, 3000: 0.000998, 30000: 0.0000999} {
		if got := bound(runs); math.Abs(got-want) > want/200 {
			t.Errorf("%d runs: %v instead of %v", runs, got, want)
		}
	}
}
