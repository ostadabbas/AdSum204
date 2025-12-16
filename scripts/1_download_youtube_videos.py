"""
YouTube Video Downloader and Metadata Collector

This script provides functionality to:
1. Search for YouTube channels by handle
2. Retrieve playlists and videos from channels
3. Download videos using yt-dlp
4. Export video metadata to Excel files

API Key Configuration:
    Set the YOUTUBE_API_KEY environment variable before running:
    export YOUTUBE_API_KEY='your_api_key_here'
"""

import os
import re
from typing import List, Dict, Optional
from pathlib import Path

import pandas as pd
import tqdm
import isodate
import yt_dlp
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# Optional: pytube workarounds (uncomment if needed)
# from pytube.innertube import _default_clients
# from pytube import cipher
# from pytube.exceptions import VideoUnavailable, RegexMatchError
# from pytube import YouTube


# ============================================================================
# Configuration
# ============================================================================

def get_api_key() -> str:
    """
    Get YouTube API key from environment variable.
    
    Returns:
        str: YouTube API key
        
    Raises:
        ValueError: If API key is not set in environment variables
    """
    api_key = os.getenv('YOUTUBE_API_KEY')
    if not api_key:
        raise ValueError(
            "YOUTUBE_API_KEY environment variable is not set. "
            "Please set it using: export YOUTUBE_API_KEY='your_api_key_here'"
        )
    return api_key


def get_youtube_service(api_key: Optional[str] = None):
    """
    Build and return YouTube API service object.
    
    Args:
        api_key: YouTube API key. If None, will be retrieved from environment.
        
    Returns:
        YouTube API service object
    """
    if api_key is None:
        api_key = get_api_key()
    return build('youtube', 'v3', developerKey=api_key)


# ============================================================================
# Pytube Workarounds (Optional - uncomment if using pytube)
# ============================================================================

# def setup_pytube_workarounds():
#     """Configure pytube to work around YouTube throttling."""
#     _default_clients["ANDROID"]["context"]["client"]["clientVersion"] = "19.08.35"
#     _default_clients["IOS"]["context"]["client"]["clientVersion"] = "19.08.35"
#     _default_clients["ANDROID_EMBED"]["context"]["client"]["clientVersion"] = "19.08.35"
#     _default_clients["IOS_EMBED"]["context"]["client"]["clientVersion"] = "19.08.35"
#     _default_clients["IOS_MUSIC"]["context"]["client"]["clientVersion"] = "6.41"
#     _default_clients["ANDROID_MUSIC"] = _default_clients["ANDROID_CREATOR"]
# 
#     def get_throttling_function_name(js: str) -> str:
#         """Extract the name of the function that computes the throttling parameter."""
#         function_patterns = [
#             r'a\.[a-zA-Z]\s*&&\s*\([a-z]\s*=\s*a\.get\("n"\)\)\s*&&\s*'
#             r'\([a-z]\s*=\s*([a-zA-Z0-9$]+)(\[\d+\])?\([a-z]\)',
#             r'\([a-z]\s*=\s*([a-zA-Z0-9$]+)(\[\d+\])\([a-z]\)',
#         ]
#         for pattern in function_patterns:
#             regex = re.compile(pattern)
#             function_match = regex.search(js)
#             if function_match:
#                 if len(function_match.groups()) == 1:
#                     return function_match.group(1)
#                 idx = function_match.group(2)
#                 if idx:
#                     idx = idx.strip("[]")
#                     array = re.search(
#                         r'var {nfunc}\s*=\s*(\[.+?\]);'.format(
#                             nfunc=re.escape(function_match.group(1))),
#                         js
#                     )
#                     if array:
#                         array = array.group(1).strip("[]").split(",")
#                         array = [x.strip() for x in array]
#                         return array[int(idx)]
#         raise RegexMatchError(
#             caller="get_throttling_function_name", pattern="multiple"
#         )
# 
#     cipher.get_throttling_function_name = get_throttling_function_name


# ============================================================================
# YouTube API Functions - Channel Operations
# ============================================================================

def get_channel_id(handle: str, api_key: Optional[str] = None) -> Optional[str]:
    """
    Get channel ID from YouTube handle.
    
    Args:
        handle: YouTube channel handle (e.g., '@LEGO' or 'LEGO')
        api_key: YouTube API key. If None, will be retrieved from environment.
        
    Returns:
        Channel ID if found, None otherwise
    """
    youtube = get_youtube_service(api_key)
    request = youtube.search().list(
        part="snippet",
        q=handle,
        type="channel"
    )
    
    try:
        response = request.execute()
        handle_clean = handle.lstrip('@').lower()
        
        for item in response['items']:
            if item['snippet']['channelTitle'].lower() == handle_clean:
                return item['snippet']['channelId']
        return None
    except HttpError as e:
        print(f"Error getting channel ID for {handle}: {e}")
        return None


def get_channel_language(channel_id: str, api_key: Optional[str] = None) -> str:
    """
    Get default language for a YouTube channel.
    
    Args:
        channel_id: YouTube channel ID
        api_key: YouTube API key. If None, will be retrieved from environment.
        
    Returns:
        Default language code (defaults to 'en' if not found)
    """
    youtube = get_youtube_service(api_key)
    request = youtube.channels().list(
        part="snippet,brandingSettings",
        id=channel_id
    )
    
    try:
        response = request.execute()
        if 'items' in response and len(response['items']) > 0:
            channel = response['items'][0]
            if 'brandingSettings' in channel and 'channel' in channel['brandingSettings']:
                language = channel['brandingSettings']['channel'].get('defaultLanguage', 'en')
                return language
        return 'en'
    except HttpError as e:
        print(f"Error getting channel language for {channel_id}: {e}")
        return 'en'


# ============================================================================
# YouTube API Functions - Playlist Operations
# ============================================================================

def get_playlists(channel_id: str, api_key: Optional[str] = None) -> List[Dict[str, str]]:
    """
    Get all playlists from a YouTube channel.
    
    Args:
        channel_id: YouTube channel ID
        api_key: YouTube API key. If None, will be retrieved from environment.
        
    Returns:
        List of dictionaries containing playlist 'id' and 'title'
    """
    youtube = get_youtube_service(api_key)
    playlists = []
    request = youtube.playlists().list(
        part="id,snippet",
        channelId=channel_id,
        maxResults=50
    )
    
    try:
        response = request.execute()
        
        while request is not None:
            for item in response['items']:
                playlists.append({
                    'id': item['id'],
                    'title': item['snippet']['title']
                })
            request = youtube.playlists().list_next(request, response)
            if request:
                response = request.execute()
        
        return playlists
    except HttpError as e:
        print(f"Error getting playlists for channel {channel_id}: {e}")
        return []


def get_videos_from_playlist(playlist_id: str, api_key: Optional[str] = None) -> List[Dict[str, str]]:
    """
    Get all videos from a YouTube playlist.
    
    Args:
        playlist_id: YouTube playlist ID
        api_key: YouTube API key. If None, will be retrieved from environment.
        
    Returns:
        List of dictionaries containing video 'id' and 'title'
    """
    youtube = get_youtube_service(api_key)
    videos = []
    request = youtube.playlistItems().list(
        part="snippet,contentDetails",
        playlistId=playlist_id,
        maxResults=50
    )
    
    try:
        response = request.execute()
        
        while request is not None:
            for item in response['items']:
                video_id = item['contentDetails']['videoId']
                video_title = item['snippet']['title']
                videos.append({
                    'id': video_id,
                    'title': video_title
                })
            request = youtube.playlistItems().list_next(request, response)
            if request:
                response = request.execute()
        
        return videos
    except HttpError as e:
        print(f"Error getting videos from playlist {playlist_id}: {e}")
        return []


# ============================================================================
# YouTube API Functions - Video Operations
# ============================================================================

def get_video_details(video_id: str, api_key: Optional[str] = None) -> Optional[Dict]:
    """
    Get detailed information about a YouTube video.
    
    Args:
        video_id: YouTube video ID
        api_key: YouTube API key. If None, will be retrieved from environment.
        
    Returns:
        Dictionary with video details (id, title, duration) or None if not found
    """
    youtube = get_youtube_service(api_key)
    request = youtube.videos().list(
        part="contentDetails,snippet",
        id=video_id
    )
    
    try:
        response = request.execute()
        if 'items' in response and len(response['items']) > 0:
            video = response['items'][0]
            duration = video['contentDetails']['duration']
            return {
                'id': video_id,
                'title': video['snippet']['title'],
                'duration': duration
            }
        return None
    except HttpError as e:
        print(f"Error getting video details for {video_id}: {e}")
        return None


def get_videos(channel_id: str, api_key: Optional[str] = None) -> List[Dict]:
    """
    Get all videos from a YouTube channel (not from playlists).
    
    Args:
        channel_id: YouTube channel ID
        api_key: YouTube API key. If None, will be retrieved from environment.
        
    Returns:
        List of dictionaries containing comprehensive video information
    """
    youtube = get_youtube_service(api_key)
    videos = []
    next_page_token = None

    try:
        while True:
            request = youtube.search().list(
                part='id,snippet',
                channelId=channel_id,
                maxResults=50,
                type='video',
                pageToken=next_page_token
            )
            response = request.execute()

            for item in tqdm.tqdm(response['items'], desc="Fetching videos"):
                video_id = item['id']['videoId']
                video_request = youtube.videos().list(
                    part='snippet,contentDetails,statistics',
                    id=video_id
                )
                video_response = video_request.execute()
                
                if not video_response.get('items'):
                    continue
                    
                video_info = video_response['items'][0]

                video_data = {
                    'id': video_id,
                    'title': video_info['snippet']['title'],
                    'description': video_info['snippet']['description'],
                    'channelId': video_info['snippet']['channelId'],
                    'channelTitle': video_info['snippet']['channelTitle'],
                    'tags': ','.join(video_info['snippet'].get('tags', [])),
                    'categoryId': video_info['snippet']['categoryId'],
                    'liveBroadcastContent': video_info['snippet']['liveBroadcastContent'],
                    'defaultLanguage': video_info['snippet'].get('defaultLanguage', ''),
                    'localized_title': video_info['snippet']['localized']['title'],
                    'localized_description': video_info['snippet']['localized']['description'],
                    'duration': video_info['contentDetails']['duration'],
                    'dimension': video_info['contentDetails']['dimension'],
                    'definition': video_info['contentDetails']['definition'],
                    'caption': video_info['contentDetails']['caption'],
                    'licensedContent': video_info['contentDetails']['licensedContent'],
                    'projection': video_info['contentDetails']['projection'],
                    'viewCount': video_info['statistics'].get('viewCount', 0),
                    'likeCount': video_info['statistics'].get('likeCount', 0),
                    'dislikeCount': video_info['statistics'].get('dislikeCount', 0),
                    'favoriteCount': video_info['statistics'].get('favoriteCount', 0),
                    'commentCount': video_info['statistics'].get('commentCount', 0),
                }

                videos.append(video_data)

            next_page_token = response.get('nextPageToken')
            if not next_page_token:
                break

        return videos
    except HttpError as e:
        print(f"Error getting videos for channel {channel_id}: {e}")
        return []


def parse_duration(duration: str) -> float:
    """
    Parse ISO 8601 duration string to seconds.
    
    Args:
        duration: ISO 8601 duration string (e.g., 'PT1M30S')
        
    Returns:
        Duration in seconds as float
    """
    try:
        parsed_duration = isodate.parse_duration(duration)
        return parsed_duration.total_seconds()
    except Exception as e:
        print(f"Error parsing duration {duration}: {e}")
        return 0.0


# ============================================================================
# Video Download Functions
# ============================================================================

def download_video_ytdlp(
    video_id: str,
    output_path: str,
    pair_id: Optional[str] = None,
    duration: Optional[float] = None,
    format_spec: str = 'best'
) -> bool:
    """
    Download a YouTube video using yt-dlp.
    
    Args:
        video_id: YouTube video ID
        output_path: Directory to save the video
        pair_id: Optional pair ID for filename
        duration: Optional duration for filename
        format_spec: Video format specification (default: 'best')
        
    Returns:
        True if download successful, False otherwise
    """
    url = f'https://www.youtube.com/watch?v={video_id}'
    
    # Construct filename
    if pair_id and duration:
        filename = f'{pair_id}_{duration}_{video_id}.%(ext)s'
    else:
        filename = f'{video_id}.%(ext)s'
    
    ydl_opts = {
        'format': format_spec,
        'outtmpl': os.path.join(output_path, filename),
        'verbose': False,
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print(f"Successfully downloaded: {video_id}")
        return True
    except yt_dlp.utils.DownloadError as e:
        print(f"Error downloading {video_id}: {str(e)}")
        return False
    except Exception as e:
        print(f"An unexpected error occurred with {video_id}: {str(e)}")
        return False


def download_videos_from_dataframe(
    df: pd.DataFrame,
    output_path: str,
    video_id_col: str = 'id',
    url_col: str = 'url',
    pair_id_col: Optional[str] = None,
    duration_col: Optional[str] = None
) -> None:
    """
    Download multiple videos from a pandas DataFrame.
    
    Args:
        df: DataFrame containing video information
        output_path: Directory to save videos
        video_id_col: Column name containing video IDs
        url_col: Column name containing video URLs
        pair_id_col: Optional column name containing pair IDs
        duration_col: Optional column name containing durations
    """
    os.makedirs(output_path, exist_ok=True)
    
    for idx, row in tqdm.tqdm(df.iterrows(), total=len(df), desc="Downloading videos"):
        video_id = row[video_id_col]
        pair_id = row[pair_id_col] if pair_id_col and pair_id_col in row else None
        duration = row[duration_col] if duration_col and duration_col in row else None
        
        download_video_ytdlp(video_id, output_path, pair_id, duration)


# ============================================================================
# Data Export Functions
# ============================================================================

def export_videos_to_excel(
    videos: List[Dict],
    output_path: str,
    handle: Optional[str] = None,
    max_duration: Optional[float] = None,
    sort_by: List[str] = None
) -> pd.DataFrame:
    """
    Export video metadata to Excel file.
    
    Args:
        videos: List of video dictionaries
        output_path: Path to save Excel file
        handle: Optional channel handle to include
        max_duration: Optional maximum duration filter (in seconds)
        sort_by: List of column names to sort by
        
    Returns:
        DataFrame containing exported videos
    """
    df = pd.DataFrame(videos)
    
    # Parse duration if present
    if 'duration' in df.columns:
        df['video_duration'] = df['duration'].apply(parse_duration)
        if max_duration:
            df = df[df['video_duration'] < max_duration]
    
    # Add handle if provided
    if handle:
        df['handle'] = handle
    
    # Sort if specified
    if sort_by:
        df = df.sort_values(by=sort_by)
    
    # Add URL column
    if 'id' in df.columns:
        df['url'] = 'https://www.youtube.com/watch?v=' + df['id']
        # Create hyperlink formula for Excel
        df['url'] = df['url'].apply(lambda x: f'=HYPERLINK("{x}", "{x}")')
    
    # Reorder columns
    priority_columns = ['handle', 'title', 'video_duration', 'id', 'url']
    if 'playlist_name' in df.columns:
        priority_columns.insert(1, 'playlist_name')
    if 'brand_name' in df.columns:
        priority_columns.insert(1, 'brand_name')
    
    ordered_columns = [col for col in priority_columns if col in df.columns]
    ordered_columns += [col for col in df.columns if col not in ordered_columns]
    df = df[ordered_columns]
    
    # Save to Excel
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    df.to_excel(output_path, index=False)
    print(f"Exported {len(df)} videos to {output_path}")
    
    return df


# ============================================================================
# Main Workflow Functions
# ============================================================================

def collect_videos_from_playlists(
    handle: str,
    output_path: str,
    api_key: Optional[str] = None,
    max_duration: float = 70.0
) -> pd.DataFrame:
    """
    Collect videos from all playlists of a channel and export to Excel.
    
    Args:
        handle: YouTube channel handle (e.g., '@LEGO')
        output_path: Path to save Excel file
        api_key: YouTube API key. If None, will be retrieved from environment.
        max_duration: Maximum video duration in seconds (default: 70)
        
    Returns:
        DataFrame containing collected videos
    """
    # Get channel ID
    channel_id = get_channel_id(handle, api_key)
    if not channel_id:
        print(f"Could not find channel ID for {handle}")
        return pd.DataFrame()
    
    # Get playlists
    playlists = get_playlists(channel_id, api_key)
    print(f"Found {len(playlists)} playlists for {handle}")
    
    # Collect videos from all playlists
    all_videos = []
    for playlist in tqdm.tqdm(playlists, desc="Processing playlists"):
        videos = get_videos_from_playlist(playlist['id'], api_key)
        for video in videos:
            video_details = get_video_details(video['id'], api_key)
            if video_details:
                video_details['playlist_name'] = playlist['title']
                video_details['brand_name'] = handle
                video_details['duration'] = parse_duration(video_details['duration'])
                all_videos.append(video_details)
    
    # Export to Excel
    df = export_videos_to_excel(
        all_videos,
        output_path,
        handle=handle,
        max_duration=max_duration,
        sort_by=['playlist_name', 'title', 'video_duration']
    )
    
    return df


def collect_videos_from_channel(
    channel_id: str,
    handle: str,
    output_path: str,
    api_key: Optional[str] = None,
    max_duration: float = 70.0
) -> pd.DataFrame:
    """
    Collect all videos from a channel (not from playlists) and export to Excel.
    
    Args:
        channel_id: YouTube channel ID
        handle: YouTube channel handle
        output_path: Path to save Excel file
        api_key: YouTube API key. If None, will be retrieved from environment.
        max_duration: Maximum video duration in seconds (default: 70)
        
    Returns:
        DataFrame containing collected videos
    """
    videos = get_videos(channel_id, api_key)
    print(f"Found {len(videos)} videos for {handle}")
    
    # Export to Excel
    df = export_videos_to_excel(
        videos,
        output_path,
        handle=handle,
        max_duration=max_duration,
        sort_by=['title', 'video_duration']
    )
    
    return df


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Example 1: Collect videos from playlists
    # handle = '@LEGO'
    # output_file = 'playlist/LEGO_filtered.xlsx'
    # df = collect_videos_from_playlists(handle, output_file, max_duration=70.0)
    
    # Example 2: Collect videos from channel
    # channel_id = 'UC_oe3z-MmiibqNtRvBKZQig'
    # handle = '@TimHortons'
    # output_file = 'videos/TimHortons_filtered.xlsx'
    # df = collect_videos_from_channel(channel_id, handle, output_file, max_duration=70.0)
    
    # Example 3: Download videos from DataFrame
    # df = pd.read_csv('adpairs_combined.csv')
    # download_videos_from_dataframe(df, '../videomedia', pair_id_col='pair_id', duration_col='video_duration')
    
    print("YouTube Video Downloader - See function docstrings for usage examples")
    print("Remember to set YOUTUBE_API_KEY environment variable!")

