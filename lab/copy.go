package main

import (
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strings"
)

const (
	home     = "https://github.com/gav4you/Golang-Development-Project"
	handbook = "lab/README.md"
	board    = "lab/QUESTIONS.md"
	newBoard = "lab/BOARD.md" // only the first lab has it
	workflow = ".github/workflows/lab.yml"
	reminder = ".claude/rules/lab.md" // Claude Code reads it when somebody starts to work in the repository
)

// copyCommand gives the repository of another project the lab, or its newest version.
func copyCommand(args []string) error {
	flags := flag.NewFlagSet("copy", flag.ExitOnError)
	folder := flags.Bool("folder", false, "only the folder lab, without its workflow and the note for Claude Code")
	flags.Parse(args)
	if flags.NArg() != 1 && flags.NArg() != 2 {
		return errors.New("copy needs the folder of another repository, and the first time three letters for its experiments, like: copy ../../npmgo NPM")
	}
	repo, to := os.DirFS(".."), flags.Arg(0)
	if _, err := fs.Stat(repo, newBoard); err != nil {
		return errors.New("this lab is a copy itself. Run it in the lab of " + home)
	}
	if _, err := os.Stat(filepath.Join(to, newBoard)); err == nil {
		return errors.New(to + " has the first lab already")
	}
	project := flags.Arg(1)
	if project == "" {
		var err error
		if project, err = letters(os.DirFS(to)); err != nil {
			return fmt.Errorf("%s: %w", to, err)
		}
	}
	files, err := fs.Glob(repo, "lab/*.go")
	if err != nil {
		return err
	}
	files = append(files, "lab/go.mod", handbook, template)
	if !*folder {
		files = append(files, workflow, reminder)
	}
	if err := exec.Command("git", append([]string{"-C", "..", "diff", "--quiet", "HEAD", "--"}, files...)...).Run(); err != nil {
		return errors.New("commit the changes of the lab first, because a copy says from which commit it is")
	}
	commit, err := exec.Command("git", "rev-parse", "HEAD").Output()
	if err != nil {
		return err
	}
	if err := copyLab(repo, files, to, project, strings.TrimSpace(string(commit))); err != nil {
		return err
	}
	fmt.Printf("%s has the lab now. Look at the changes there with git diff, and fill in the board.\n", to)
	return nil
}

// copyLab writes the files that are the same in every project into the directory to. The board and the
// experiments there belong to the project, so it only starts a board where there is none.
func copyLab(repo fs.FS, files []string, to, project, commit string) error {
	if _, err := os.Stat(filepath.Join(to, board)); errors.Is(err, fs.ErrNotExist) {
		files = append(files, newBoard)
	}
	// A file that the program doesn't have any more would still be compiled there.
	old, err := filepath.Glob(filepath.Join(to, "lab", "*.go"))
	if err != nil {
		return err
	}
	for _, file := range old {
		if err := os.Remove(file); err != nil {
			return err
		}
	}
	for _, file := range files {
		text, err := fs.ReadFile(repo, file)
		if err != nil {
			return err
		}
		out := plain(text)
		switch file {
		case handbook:
			out = strings.Replace(outside(out, files, commit), "\n", fmt.Sprintf(`

> This is a copy from [Golang-Development-Project](%s/tree/%s/lab) (commit %.7s, licence MPL-2.0).
> All our projects have the same, so change it in [the first lab](%s/tree/main/lab), which copies it
> again. The [board](QUESTIONS.md) and the [experiments](experiments) belong to this project.
`, home, commit, commit, home), 1)
		case template:
			first, err := letters(repo)
			if err != nil {
				return err
			}
			out = strings.ReplaceAll(out, first+"-000", project+"-000")
		case newBoard:
			file = board
		}
		target := filepath.Join(to, filepath.FromSlash(file))
		if err := os.MkdirAll(filepath.Dir(target), 0o777); err != nil {
			return err
		}
		if err := os.WriteFile(target, []byte(out), 0o666); err != nil {
			return err
		}
	}
	return nil
}

// outside changes the links in the handbook to what isn't among the files, so that they lead to the first lab.
func outside(text string, files []string, commit string) string {
	return link.ReplaceAllStringFunc(text, func(found string) string {
		target := link.FindStringSubmatch(found)[1]
		name := path.Join(path.Dir(handbook), target)
		page, _, _ := strings.Cut(name, "#")
		if target[0] == '#' || strings.Contains(target, ":") || slices.Contains(files, page) || page == board || page == "lab/experiments" {
			return found
		}
		return fmt.Sprintf("](%s/blob/%s/%s)", home, commit, name)
	})
}
