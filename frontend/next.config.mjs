/** @type {import('next').NextConfig} */
const nextConfig = {
  // Allow <img> to load MJPEG stream from backend
  images: {
    unoptimized: true,
  },
};

export default nextConfig;
