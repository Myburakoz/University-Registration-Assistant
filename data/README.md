# Data files

All data is fictional. Harbor University, its rules, students and courses were made up for this project.

The records are a snapshot taken on 11 January 2027: final grades for Fall 2026 are recorded, and the Spring 2027 term has not started yet. "This term" means Spring 2027.

## Regulation PDFs

| File | Title | Pages |
|---|---|---|
| `regulations/academic-regulations.pdf` | Academic Regulations 2026-2027 | 16 |
| `regulations/registration-handbook.pdf` | Registration Handbook, Spring 2027 | 12 |
| `regulations/course-catalogue.pdf` | Undergraduate Course Catalogue 2026-2027 | 12 |

Page numbers (pages counted from 1) match the "Page n of N" footer on each page.

## `students.json`

5 students. Top level: `as_of` (snapshot date) and `students` (a list). One record, shortened:

```json
{
  "student_id": "S-1001",
  "name": "Lena Ortiz",
  "program": "Computer Science",
  "completed_courses": [
    {
      "course": "CS101",
      "title": "Introduction to Programming",
      "credits": 3,
      "term": "Fall 2025",
      "grade": "B+"
    },
    {
      "course": "MATH201",
      "title": "Calculus I",
      "credits": 4,
      "term": "Fall 2025",
      "grade": "B"
    },
    "..."
  ],
  "current_term": "Spring 2027",
  "current_enrollment": [
    {
      "course": "CS301",
      "section": "A",
      "title": "Algorithms",
      "credits": 3,
      "meeting": "TR 09:30-10:45"
    },
    "..."
  ],
  "current_credits": 13,
  "earned_credits": 36,
  "cumulative_gpa": 3.15,
  "holds": []
}
```

- `completed_courses` lists every attempt, including repeated courses, with the term and the letter grade.
- `current_enrollment` lists the Spring 2027 sections the student is registered in.
- `current_credits` is the sum of the credits in `current_enrollment`.
- `earned_credits` and `cumulative_gpa` are computed by the registrar under the Academic Regulations.
- `holds` is a list of holds on the record; it is empty when there are none.

## `courses.json`

The 14 courses on the Spring 2027 schedule. Top level: `term`, `as_of` and `courses` (a list). One course:

```json
{
  "code": "CS101",
  "title": "Introduction to Programming",
  "credits": 3,
  "sections": [
    {
      "section": "A",
      "days": "MWF",
      "start": "09:00",
      "end": "09:50",
      "room": "Harbor Hall 110",
      "instructor": "Dr. Elena Varga",
      "capacity": 60,
      "enrolled": 41,
      "free_seats": 19,
      "waitlisted": 0,
      "waitlist_capacity": 10
    },
    {
      "section": "B",
      "days": "TR",
      "start": "11:00",
      "end": "12:15",
      "room": "Harbor Hall 110",
      "instructor": "Dr. Elena Varga",
      "capacity": 60,
      "enrolled": 58,
      "free_seats": 2,
      "waitlisted": 0,
      "waitlist_capacity": 10
    }
  ]
}
```

- `days` uses M, T, W, R and F for Monday to Friday (R is Thursday).
- `free_seats` is `capacity - enrolled`.
- `waitlisted` and `waitlist_capacity` describe the section's waitlist.

Prerequisites and restrictions are **not** in this file. They are in the course catalogue PDF.

## `questions.csv`

20 practice questions, with the columns `question_id` and `question`. Questions about a student's own record include the student id in the text.

## `expected.csv`

The answer key for the practice questions:

| Column | Contents |
|---|---|
| `question_id` | Matches `questions.csv` |
| `category` | One of: combined, course, not_in_data, rule, student |
| `key_facts` | Facts a correct answer must contain, separated by `;` |
| `expected_sources` | `document:page` pairs that state the rules the answer depends on, separated by `;`; empty when no document is needed |
| `expected_tools` | The tools a good answer uses, separated by `;` |

A `not_in_data` question has no answer in the documents or records; the correct answer says so.
