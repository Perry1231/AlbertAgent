from tools.file_tools import (
    read_json_file,
    save_text_to_file,
)

from tools.tools import (
    calculate_discount,
    get_current_time,
)

from tools.math_tools import (
    sum_tool,
    divide_tool,
    multiply_tool,
    subtract_tool,
)

from tools.web_tool import (
    visit_webpage,
    smart_web_scraper,
    search,
)

from tools.code_execution import (
    execute_python_code,
)

from tools.api_tools import (
    get_crypto_price,
    fetch_json_api,
    search_json_api,
    get_weather_forecast,
)

from tools.media_tools import (
    transcribe_audio,
    analyze_image,
    get_youtube_transcript,
)

from tools.audio_tools import transcribe_audio
from tools.media_tools import (
    analyze_image,
    get_youtube_transcript,
)


ALL_TOOLS = [
    calculate_discount,
    sum_tool,
    divide_tool,
    multiply_tool,
    subtract_tool,
    get_current_time,
   

    visit_webpage,
    search,

    execute_python_code,

    get_crypto_price,
    fetch_json_api,
    get_weather_forecast,

    read_json_file,
    save_text_to_file,

    smart_web_scraper,

    transcribe_audio,
    analyze_image,
    get_youtube_transcript    
]