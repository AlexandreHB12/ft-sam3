---
applyTo: "**/*.py"
---

# General coding guidelines for python language

## Naming Conventions

- Use `snake_case` for variable names, function names, and method names.
- Use `PascalCase` for class names.
- Use `UPPER_SNAKE_CASE` for constants.
- Prefix private variables and methods with a single underscore `_`.

## Typing and Type Hints

- Use type hints for function parameters and return types to improve code readability and maintainability.
- Use the `typing` module for complex type hints, such as `List`, `Dict`, `Optional`, etc.
- Avoid using `Any` type hint unless absolutely necessary, as it defeats the purpose of type hints and can lead to less maintainable code.

## Logging and printing

- Use the `logging` module for logging messages instead of using `print()`.
- If the `logging` module is not available, you are allowed to import it in a `utils.py` file at the root of the source folder.
- Configure logging to include timestamps and log levels :

  ```python
  import logging

  logging.basicConfig(
      format='%(asctime)s - %(levelname)s - %(message)s',
      level=logging.INFO
  )
  ```

- Use appropriate log levels: `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL`.
- NEVER uses emojis, emoticons, or special characters in log messages.
- Limit the addition of print nad logging statements to a minimum necessary for debugging and monitoring purposes.

## Code Structure

- NEVER make important architectural decisions alone. Always discuss with the user and make them validate the decisions.
- Organize code into modules and packages for better maintainability.
- Follow the Single Responsibility Principle: each module, class, or function should have one responsibility.
- Use docstrings to document modules, classes, and functions. Follow the [PEP 257](https://www.python.org/dev/peps/pep-0257/) conventions for docstrings.
- Keep functions and methods short and focused. If a function exceeds 50 lines, consider refactoring it into smaller functions.
- KISS Principle: Keep It Simple, Stupid. Avoid unnecessary complexity in code.
- ALWAYS import modules at the top of the file, after any module comments and docstrings, and before module globals and constants. NEVER import modules inside functions or methods.

## Error Handling

- Use exceptions for error handling. Avoid using return codes to indicate errors.
- Use specific exception types instead of catching general exceptions.
- Favor the use of `logger.exception()` rather than `logger.error()` when logging exceptions, as it provides a full stack trace.
- Use `logger.error()` for logging error messages that are not exceptions.
- You are not forced to catch every exception. Let the code crash if you don't have a meaningful way to handle the exception.

## Testing

- Write unit tests for atomic functions and methods.
- Use `pytest` framework to write and run tests.
- Aim for high test coverage, but prioritize meaningful tests over coverage percentage.
- If it is simpler and more meaningful to write integration tests instead of unit tests, prefer writing integration tests.

## Running console bash commands

- Always ask to run the following command when it is the first time you need to run a bash/zsh command in the current session :

```bash
source .venv/bin/activate
```
