from main import (
    calculator,
    date_and_time,
    file_create,
    file_search,
    system_information,
)


TEST_DIRECTORY = r"D:\MSC AI"


def run_tests() -> None:
    print("1. Calculator:")
    print(calculator.invoke({"expression": "25 * 4"}))

    print("\n2. Date and time:")
    print(date_and_time.invoke({}))

    print("\n3. File search:")
    print(file_search.invoke({"directory": TEST_DIRECTORY, "pattern": "*.pdf"}))

    print("\n4. File creation:")
    print(
        file_create.invoke(
            {
                "path": TEST_DIRECTORY + r"\test.txt",
                "content": "Hello World",
            }
        )
    )

    print("\n5. System information:")
    print(system_information.invoke({}))


if __name__ == "__main__":
    run_tests()
