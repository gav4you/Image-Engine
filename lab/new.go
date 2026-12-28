package main

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// newCommand makes the folder of a new experiment, with a record to fill in.
func newCommand(args []string) error {
	if len(args) != 2 {
		return errors.New("new needs a short name and a question, like: new start-up-order \"Which package starts first?\"")
	}
	name, question := args[0], args[1]
	repo := os.DirFS("..")
	project, err := letters(repo)
	if err != nil {
		return err
	}
	all, err := records(repo)
	if err != nil {
		return err
	}
	number := 1
	if len(all) > 0 {
		fmt.Sscanf(all[len(all)-1].id(), project+"-%d", &number)
		number++
	}
	id := fmt.Sprintf("%s-%03d", project, number)
	folder := id + "-" + name
	if !folderName.MatchString(folder) {
		return fmt.Errorf("%q: a name has small letters, digits and hyphens", name)
	}
	record, err := fs.ReadFile(repo, template)
	if err != nil {
		return err
	}
	text := strings.NewReplacer(
		project+"-000", id,
		"QUESTION", question,
		"DATE", time.Now().Format("2 January 2006"),
	).Replace(plain(record))
	dir := filepath.Join("experiments", folder)
	if err := os.Mkdir(dir, 0o777); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "README.md"), []byte(text), 0o666); err != nil {
		return err
	}
	fmt.Printf("lab/experiments/%s/README.md: write the prediction first, and add %s to QUESTIONS.md.\n", folder, id)
	return nil
}
