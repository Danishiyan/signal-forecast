"""Send eight SNR readings to the local prediction API."""
import argparse
import httpx

EXAMPLE = [10.62, 2.01, 10.86, 15.25, 16.69, 16.30, 14.76, 13.67]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readings", nargs="*", type=float, help="Eight readings, oldest first")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        response = httpx.post(f"http://127.0.0.1:{args.port}/predict",
                              json={"snr_db": args.readings or EXAMPLE}, trust_env=False)
        response.raise_for_status()
    except httpx.RequestError:
        raise SystemExit("Cannot reach the local API. Start Uvicorn and check the port.")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 422:
            raise SystemExit("Expected eight finite SNR readings in dB.")
        raise SystemExit(f"Server returned HTTP {exc.response.status_code}.")
    except ValueError:
        raise SystemExit("Use finite numbers for all readings.")
    data = response.json()
    print(f"Forecast in {data['horizon_ms']} ms = {data['predicted_snr_db']:.3f} dB")


if __name__ == "__main__":
    main()
