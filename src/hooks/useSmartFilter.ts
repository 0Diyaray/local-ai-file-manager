import { useState, useEffect, useMemo } from 'react';
import { smartFilter } from '../services/api';
import type { FileItem } from '../types';

export function useSmartFilter(items: FileItem[], currentPath: string) {
  const [filterQuery, setFilterQuery] = useState("");
  const [isSmartFiltering, setIsSmartFiltering] = useState(false);
  const [activeFilters, setActiveFilters] = useState<any>(null);
  const [semanticResults, setSemanticResults] = useState<any[]>([]);

  // 1. Fetch filters and semantic results from backend when query changes
  useEffect(() => {
    if (!filterQuery.trim()) {
      setActiveFilters(null);
      setSemanticResults([]);
      setIsSmartFiltering(false);
      return;
    }

    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setIsSmartFiltering(true);
      try {
        const { filters, semantic_results } = await smartFilter(filterQuery, currentPath, controller.signal);
        setActiveFilters(filters);
        setSemanticResults(semantic_results || []);
      } catch (err: any) {
        if (err.name !== "AbortError") {
          console.error("Smart filter failed:", err);
        }
      } finally {
        setIsSmartFiltering(false);
      }
    }, 400);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [filterQuery, currentPath]);

  // 2. Compute filtered items locally whenever activeFilters, semanticResults, or items change
  const smartFilteredItems = useMemo(() => {
    if (!activeFilters) return null;

    // Technical Filtering (Lexical/Metadata)
    let results = [...items];

    if (activeFilters.name_starts) {
      const prefix = activeFilters.name_starts.toLowerCase();
      results = results.filter(i => i.name.toLowerCase().startsWith(prefix));
    }
    if (activeFilters.name_contains) {
      const term = activeFilters.name_contains.toLowerCase();
      results = results.filter(i => i.name.toLowerCase().includes(term));
    }
    if (activeFilters.extension) {
      if (Array.isArray(activeFilters.extension)) {
        const exts = activeFilters.extension.map((e: string) => e.toLowerCase().replace(".", ""));
        results = results.filter(i => {
          const fileExt = i.name.toLowerCase().split('.').pop() || '';
          return exts.includes(fileExt);
        });
      } else {
        const ext = activeFilters.extension.toLowerCase().replace(".", "");
        results = results.filter(i => i.name.toLowerCase().endsWith(`.${ext}`));
      }
    }


    // Category Groups
    if (activeFilters.file_type_group) {
      const group = activeFilters.file_type_group;
      const imageExts = ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'svg', 'heic'];
      const docExts = ['pdf', 'doc', 'docx', 'txt', 'rtf', 'odt', 'pages', 'md'];
      const videoExts = ['mp4', 'mov', 'avi', 'mkv', 'wmv', 'flv', 'webm'];
      const audioExts = ['mp3', 'wav', 'ogg', 'm4a', 'flac', 'aac'];
      const archiveExts = ['zip', 'rar', '7z', 'tar', 'gz'];

      results = results.filter(i => {
        const ext = i.name.toLowerCase().split('.').pop() || '';
        if (group === 'image') return imageExts.includes(ext);
        if (group === 'document') return docExts.includes(ext);
        if (group === 'video') return videoExts.includes(ext);
        if (group === 'audio') return audioExts.includes(ext);
        if (group === 'archive') return archiveExts.includes(ext);
        return true;
      });
    }

    if (activeFilters.min_size_mb) {
      results = results.filter(i => i.size >= activeFilters.min_size_mb * 1024 * 1024);
    }
    if (activeFilters.max_size_mb) {
      results = results.filter(i => i.size <= activeFilters.max_size_mb * 1024 * 1024);
    }

    // Filter and Sort by Semantic Results
    if (activeFilters.semantic_query) {
      // Assign scores and semantic metadata to our filtered results
      let scoredResults = results.map(i => {
        const normPath = i.path.replace(/\\/g, '/').toLowerCase();
        const semMatch = semanticResults.find(r => r.path.replace(/\\/g, '/').toLowerCase() === normPath);
        
        let score = 0;
        let domain = i.domain;
        let isIndexed = false;

        if (semMatch) {
          score = semMatch.combined_score || 0;
          domain = semMatch.domain;
          isIndexed = true;
        }

        // Lexical fallback/boost: if the file name contains any search terms (minimum 3 characters)
        const queryTerms = activeFilters.semantic_query
          .toLowerCase()
          .split(/\s+/)
          .filter((term: string) => term.length >= 3);
        
        const hasLexicalMatch = queryTerms.length > 0
          ? queryTerms.some((term: string) => i.name.toLowerCase().includes(term))
          : i.name.toLowerCase().includes(activeFilters.semantic_query.toLowerCase().trim());

        if (hasLexicalMatch) {
          score = Math.max(score, 0.8);
        }

        return {
          ...i,
          score,
          domain,
          is_indexed: isIndexed
        };
      });

      // We ONLY keep items that have a positive semantic score (> 0)
      scoredResults = scoredResults.filter(i => (i.score || 0) > 0);

      // Sort everything by score descending, putting semantic matches on top
      scoredResults.sort((a, b) => (b.score || 0) - (a.score || 0));
      results = scoredResults;
    }

    return results;
  }, [items, activeFilters, semanticResults, currentPath]);

  // 3. Remove a specific active filter locally
  const removeActiveFilter = (key: string) => {
    setActiveFilters((prev: any) => {
      if (!prev) return null;
      const next = { ...prev };
      next[key] = null;
      return next;
    });
    if (key === 'semantic_query') {
      setSemanticResults([]);
    }
  };

  return {
    filterQuery,
    setFilterQuery,
    smartFilteredItems,
    isSmartFiltering,
    activeFilters,
    removeActiveFilter
  };
}
