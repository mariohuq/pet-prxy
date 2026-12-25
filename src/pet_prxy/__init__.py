import uvicorn

from pet_prxy.config import Config


def main():
    config = Config.from_env()
    uvicorn.run(
        "pet_prxy.api:app",
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
    )


if __name__ == "__main__":
    main()